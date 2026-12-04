# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive EPLB and synthetic-perfect-router bridge for Kimi K3.1 Pro NVFP4 Sm107Dep16.

Wires PR #22100's ``AdaptiveMoeLoadBalancer`` (MNNVL 7-plane weight/scale transport, live GPU
decode calibration, online share solver & replica publisher, and in-dispatch MegaMoE routing +
statistics) onto ``KimiK31ProNvfp4Sm107Dep16Core`` without duplicating any expert weight tensor.
"""

from __future__ import annotations

import os
import time
import weakref
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import pynvml
import torch
from torch import nn

from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .kernels.moe.rubin_megamoe import (
    TOPK_DTYPE,
    MegaMoeBucket,
    MegaMoeWorkspace,
    bucket_for,
    run_in_bucket,
    select_bucket,
    stage,
)
from .ops.moe.rubin_megamoe_quantize import rubin_megamoe_quantize


_SLOT_PLANE_ALIGNMENTS: tuple[tuple[str, int], ...] = (
    ("fc1_w", 512),
    ("fc1_s", 512),
    ("fc2_w", 512),
    ("fc2_s", 512),
    ("fc31_alpha", 16),
    ("fc2_alpha", 16),
    ("fc1_norm_const", 16),
)


class _RouteStagingView:
    """Bucket index & weight staging handed to ``AdaptiveMoeLayerLoadBalancer.route`` / ``LiveTimer``."""

    __slots__ = ("topk_idx", "topk_weights", "bucket", "live_row_word")

    def __init__(
        self,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        bucket: int,
        live_row_word: Optional[torch.Tensor],
    ) -> None:
        self.topk_idx = topk_idx
        self.topk_weights = topk_weights
        self.bucket = bucket
        self.live_row_word = live_row_word


class K31Dep16AdaptiveMoEBackend(nn.Module):
    """Per-layer ``AdaptiveEplbBackend`` sharing the 7 slot ``Parameter`` objects with ``core.w``."""

    is_adaptive_eplb_backend = True

    def __init__(self, core: Any, global_layer_idx: int, layer_load_balancer: Any) -> None:
        super().__init__()
        from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEStaticCapability

        self.capabilities = MoEStaticCapability(supports_adaptive_eplb=True)
        self._core_ref = weakref.ref(core)
        self.global_layer_idx = int(global_layer_idx)
        self.layer_idx = int(layer_load_balancer.layer_idx)
        self.layer_load_balancer = layer_load_balancer
        self.adaptive_eplb_block: Optional[object] = None
        self._calib_bucket: Optional[MegaMoeBucket] = None
        self._handed_staging = False
        self._decode_tactic_source = "uninitialized"

    def get_parameter(self, target: str) -> nn.Parameter:
        core = self._core_ref()
        if core is None:
            raise AttributeError(f"core was released before get_parameter({target!r})")
        key = f"l{self.global_layer_idx}_moe_{target}"
        if key not in core.w:
            raise AttributeError(f"{type(self).__name__} has no parameter {target!r} ({key!r})")
        return core.w[key]

    @property
    def fc31_in_scale(self) -> nn.Parameter:
        core = self._core_ref()
        if core is None:
            raise AttributeError("core was released before fc31_in_scale")
        return core.w[f"l{self.global_layer_idx}_moe_fc31_in_scale"]

    @property
    def slot_id_dtype(self) -> torch.dtype:
        return TOPK_DTYPE

    def slot_weight_planes(self) -> List[Tuple[str, int]]:
        return list(_SLOT_PLANE_ALIGNMENTS)

    def check_weights_movable(self) -> None:
        if self.adaptive_eplb_block is not None:
            raise RuntimeError(
                f"MoE layer {self.global_layer_idx} slot planes were already moved into MNNVL"
            )

    def serve_home_slots(self) -> None:
        """Detach replica slots when ``balance='off'`` so the model runs on its 56 home experts."""
        core = self._core_ref()
        if core is None:
            return
        home = int(core.dims.local_experts)
        for plane, _ in _SLOT_PLANE_ALIGNMENTS:
            param = self.get_parameter(plane)
            if param.shape[0] != home:
                param.data = param.data[:home].contiguous()
        core._serve_home_slots_if_needed()

    def route_staging(
        self, num_tokens: int, top_k: int, device: torch.device
    ) -> Optional[_RouteStagingView]:
        core = self._core_ref()
        if core is None or self._calib_bucket is None:
            return None
        b = self._calib_bucket
        if top_k != core.dims.num_experts and top_k != 16:
            return None
        if num_tokens > b.max_tokens:
            return None
        self._handed_staging = True
        return _RouteStagingView(b.topk_idx, b.topk_weights, b.max_tokens, None)

    def _experts_tuple(self) -> tuple:
        return tuple(self.get_parameter(name) for name, _ in _SLOT_PLANE_ALIGNMENTS)

    def _decode_tactic(self, tokens: int) -> Optional[Tuple]:
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

        core = self._core_ref()
        ws: MegaMoeWorkspace = core._rt.megamoe
        max_t = select_bucket(ws, int(tokens)).max_tokens
        key = op.megamoe_launch_key(
            ws.ep_size,
            ws.top_k,
            ws.num_local_experts,
            ws.hidden,
            ws.intermediate,
            max_t,
            "bf16",
        )
        launched = op._MEGAMOE_LAUNCHED_TACTICS.get(key)
        if launched is not None:
            self._decode_tactic_source = "a launch"
            return launched
        self._decode_tactic_source = "the default tables, no launch yet"
        return op._default_megamoe_tactic_for_problem(
            sm_version=get_sm_version(),
            max_tokens_per_rank=max_t,
            num_tokens=int(tokens),
            apply_topk_in_fc1=False,
            in_kernel_fc2_reduce=False,
            combine_format="bf16",
        )

    def decode_calibration_identity(self, tokens: List[int]) -> Dict[str, object]:
        core = self._core_ref()
        ws: MegaMoeWorkspace = core._rt.megamoe
        tactics, buckets, tiles = {}, {}, {}
        for t in tokens:
            try:
                buckets[str(int(t))] = int(select_bucket(ws, int(t)).max_tokens)
            except RuntimeError:
                continue
            tactic = self._decode_tactic(int(t))
            tactics[str(int(t))] = "autotune" if tactic is None else repr(tactic)
            tiles[str(int(t))] = None if tactic is None else int(tactic[0][0])
            logger.info(
                f"K3.1 MegaMoE decode bucket of {t} tokens: tile rows {tiles[str(int(t))]}, "
                f"tactic from {self._decode_tactic_source}"
            )
        return dict(
            backend=type(self).__name__,
            combine_format="bf16",
            hidden_size=int(ws.hidden),
            intermediate_size=int(ws.intermediate),
            expand_intermediate_size=int(2 * ws.intermediate),
            num_experts=int(core.dims.num_experts),
            top_k=int(ws.top_k),
            tactics=tactics,
            launch_buckets=buckets,
            tile_rows=tiles,
        )

    def decode_time_model(
        self, expert_bytes: int, rates: Tuple[float, float], *, tile_rows: int
    ) -> Dict[str, float]:
        core = self._core_ref()
        ws: MegaMoeWorkspace = core._rt.megamoe
        bandwidth, peak = rates
        inner = int(2 * ws.intermediate) + int(ws.intermediate)
        row_us = 2.0 * ws.hidden * inner / peak * 1e6
        return dict(
            per_active_slot_us=expert_bytes / bandwidth * 1e6,
            per_extra_tile_us=tile_rows * row_us,
            per_row_us=row_us,
            hot_slot_extra_tile_us=tile_rows / 2 * row_us,
            scale=1.0,
            tile_rows=int(tile_rows),
        )

    @staticmethod
    def max_sm_clock_mhz() -> int:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(get_device_uuid(torch.cuda.current_device()))
            return pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
        finally:
            pynvml.nvmlShutdown()

    def prepare_time_decode_steps(self, tokens: int, sm_clock_mhz: int) -> Callable:
        core = self._core_ref()
        ws: MegaMoeWorkspace = core._rt.megamoe
        device = torch.device("cuda", torch.cuda.current_device())
        top_k = int(ws.top_k)
        tokens = int(tokens)
        bucket = bucket_for(ws, tokens, tokens)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(ws.ep_rank))
        x = torch.randn((tokens, ws.hidden), generator=generator, device=device, dtype=torch.bfloat16)
        scales = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        experts = self._experts_tuple()
        in_scale = self.fc31_in_scale

        def launch(step: Callable[[], torch.Tensor]) -> None:
            self._calib_bucket = bucket
            self._handed_staging = False
            try:
                ids = step()
            finally:
                self._calib_bucket = None
            handed, self._handed_staging = self._handed_staging, False
            rubin_megamoe_quantize(
                x, in_scale, bucket.activation, bucket.activation_sf, bucket.topk_idx, bucket.topk_weights
            )
            if not handed:
                stage(bucket, None, None, ids, scales, tokens, top_k, False)
            run_in_bucket(ws, bucket, experts, tokens, adaptive_kwargs=None)

        @torch.inference_mode()
        def time_steps(steps, *, warmup, iters):
            launch(steps[0])
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(warmup + iters):
                launch(steps[0])
            host_us = (time.perf_counter() - start) * 1e6 / (warmup + iters)
            torch.cuda.synchronize()
            cycles = int(2 * host_us * (warmup + iters) * sm_clock_mhz)
            events = []
            for s in steps:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                torch.cuda._sleep(cycles)
                for _ in range(warmup):
                    launch(s)
                ev0.record()
                for _ in range(iters):
                    launch(s)
                ev1.record()
                events.append((ev0, ev1))
            torch.cuda.synchronize()
            return [a.elapsed_time(b) * 1e3 / iters for a, b in events], host_us

        return time_steps


def register_adaptive_eplb_layers(core: Any) -> Tuple[Optional[nn.ModuleList], dict[int, Any]]:
    """Register every MoE layer of ``core`` with an active ``AdaptiveMoeLoadBalancer``, if any."""
    if getattr(core, "role", None) != "generation":
        return None, {}
    try:
        from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import get_moe_load_balancer

        lb = get_moe_load_balancer()
    except Exception:
        lb = None
    if lb is None or getattr(getattr(lb, "config", None), "mode", None) != "adaptive":
        return None, {}

    d = core.dims
    slots = d.local_slots or d.local_experts
    backends = nn.ModuleList()
    handles: dict[int, Any] = {}
    for i in d.moe_layers:
        handle = lb.add_layer(
            expert_count=d.num_experts,
            top_k=16,
            slot_count_per_rank=slots,
        )
        backend = K31Dep16AdaptiveMoEBackend(core, i, handle)
        backends.append(backend)
        handles[i] = handle
    return backends, handles


def adaptive_in_dispatch_kwargs(
    layer_lb: Any,
    bucket: MegaMoeBucket,
    num_tokens: int,
    *,
    first: bool,
    multi_chunk: bool = False,
) -> Optional[dict]:
    """Build ``adaptive_route_*`` kwargs when ``bucket``'s dispatch router maps & counts routes."""
    if layer_lb is None or not bucket.routes_adaptive:
        return None
    r = layer_lb.router_route(first=first)
    if r is None:
        return None
    from tensorrt_llm._torch.moe import live_rows

    table_row, stats_rows, stats_forwards, stats_enabled, first_flag = r
    dev = bucket.combine_output.device
    word = None
    if not multi_chunk and bucket.masks_invalid_routes:
        word = live_rows.current_word(dev)
    if word is None:
        word = live_rows.all_rows_word(dev)
    return dict(
        adaptive_route_experts=int(layer_lb.expert_count),
        adaptive_route_tables=table_row,
        adaptive_route_stats=stats_rows,
        adaptive_route_forwards=stats_forwards,
        adaptive_route_stats_enabled=stats_enabled,
        adaptive_route_live_word=word,
        adaptive_route_stats_tokens=int(num_tokens),
        adaptive_route_stats_first=bool(first_flag),
    )


def map_routes_fallback(
    layer_lb: Any,
    ids: torch.Tensor,
    *,
    first: bool,
    last: bool,
) -> torch.Tensor:
    """Fallback route mapping + statistics via ``trtllm::adaptive_eplb_route_into`` when a mixed
    prefill+decode step or a non-adaptive-router bucket runs."""
    if layer_lb is None or ids.shape[0] == 0:
        return ids
    layer_lb.update_local_statistic(ids, is_first_stage=first, is_last_stage=last)
    return layer_lb.route(ids)


class PerfectRouterTables(NamedTuple):
    """Precomputed synthetic-perfect-router logits & zero bias for ``ENABLE_PERFECT_ROUTER=1``."""

    logits: torch.Tensor  # [max_rows, 896] FP32
    zero_bias: torch.Tensor  # [896] FP32


def build_perfect_router_tables(
    num_experts: int,
    top_k: int,
    ep_size: int,
    ep_rank: int,
    max_rows: int,
    device: torch.device,
) -> Optional[PerfectRouterTables]:
    """Build deterministic uniform expert-load router inputs when ``ENABLE_PERFECT_ROUTER=1``."""
    if os.environ.get("ENABLE_PERFECT_ROUTER", "0") not in ("1", "expert_ids"):
        return None
    from tensorrt_llm._torch.moe.fused_moe.routing import FlatTopKPerfectRouterPlanner

    expert_ids = FlatTopKPerfectRouterPlanner._get_balanced_expert_indices(
        max_rows, num_experts, top_k, ep_size, ep_rank, device
    ).long()
    logits = torch.full((max_rows, num_experts), -20.0, dtype=torch.float32, device=device)
    logits.scatter_(1, expert_ids, 20.0)
    zero_bias = torch.zeros(num_experts, dtype=torch.float32, device=device)
    if ep_rank == 0:
        logger.info(
            f"Kimi K3.1 Rubin synthetic perfect router enabled: max_rows={max_rows}, "
            f"num_experts={num_experts}, top_k={top_k}, ep_size={ep_size}"
        )
    return PerfectRouterTables(logits=logits.contiguous(), zero_bias=zero_bias.contiguous())
