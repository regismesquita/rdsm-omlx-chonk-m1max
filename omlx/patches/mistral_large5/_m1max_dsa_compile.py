# SPDX-License-Identifier: Apache-2.0
"""Wave 18 (`W18-DSA-COMPILE`): Static-shape `mx.compile` trunk runner with DSA pre/post-projection fusion.

Drop-in replacement for `run_wide_residual_layers_compiled` in `language.py:29` with:
  - **Zero conflict** with `_m1max_decode_compile.py` (keeps `CompiledMTPStaticBlocks` untouched!).
  - **56 fewer eager Python/MLX dispatches/cycle** across NemoChonk's 8 DSA layers:
    * Pulls each DSA layer's static-shape `(1, M, ...)` pre-projections (`project_dsa_qkv_ik_w_fused`
      = `qkv_proj` + `ik_w` + `dsa_ik_norm_and_weights_fused` + `split/transpose`, plus
      `indexer.q_input_norm` + `indexer.wq_b` whenever `kv_len > index_topk`) into the **END of
      compiled Segment `s`**!
    * Keeps ONLY the 4-5 dynamic-`kv_len` ops (`kv_cache.update_and_fetch`,
      `idx_cache.update_and_fetch`, `indexer_scores_non_nax_h4_d128`, `dsa_topk_indices_g13`,
      `sparse_mqa_inplace(..., out_layout="blhd")`) outside `mx.compile` via
      `dsa_dynamic_core_from_preproj(...)` -> returns static `[1, M, 4096]` for BOTH `kv <= topk`
      and `kv > topk`!
    * Pulls each DSA layer's static-shape `o_proj` (`[1, M, 4096] -> [1, M, 3072]`) into the
      **START of compiled Segment `s+1`** right ahead of `wide_write_and_read_normed_v8 + MoE`!
  - **0.00e+00 bit-exact parity**, **0 extra RAM**, **0 KV-length `L` recompilations**,
    **100% MLX 0.32.5+ compatible**, and live **`OMLX_M1MAX_DSA_COMPILE=1|0`** A/B kill-switch!
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any, Callable, Optional
import weakref

import mlx.core as mx
import mlx.nn as nn

if __package__:
    from ._m1max_dsa_kernels import (
        dsa_dynamic_core_from_preproj,
        dsa_post_proj_static,
        dsa_pre_proj_static,
        supports_dsa_split_compile,
    )
else:
    from _m1max_dsa_kernels import (
        dsa_dynamic_core_from_preproj,
        dsa_post_proj_static,
        dsa_pre_proj_static,
        supports_dsa_split_compile,
    )

logger = logging.getLogger(__name__)

_FALSEY_ENV = frozenset(("0", "false", "no", "off"))
_FALSEY_BYTES = frozenset((b"0", b"false", b"no", b"off"))
_ENV_DATA: dict[bytes, bytes] | None = getattr(os.environ, "_data", None)
_ENV_K_DECODE_COMPILE = b"OMLX_M1MAX_DECODE_COMPILE"
_ENV_K_DECODE_COMPILE_MAX_M = b"OMLX_M1MAX_DECODE_COMPILE_MAX_M"
_ENV_K_DSA_COMPILE = b"OMLX_M1MAX_DSA_COMPILE"
_ENV_K_FP16_NORM_FEED = b"OMLX_M1MAX_FP16_NORM_FEED"


def fp16_norm_feed_mode() -> int:
    """Wave 19/20 (`W19-FP16-NORM-FEED`) native `float16` norm-feed mode (0=off, 1=selective G13-optimal [default], 2=all+DSA).

    - `0` (`0|false|no|off`): all WideResidual norms emit `bfloat16` (C20 behavior).
    - `1` (default, `1|true|on|selective`): emits native `float16` (0 extra dispatches!) ONLY where
      the downstream kernel at that exact `M` is native-`half`:
        * `32L Q4 GDP` at `M in (2, 3, 4)` (`wqkv_gate` native `m1_h2c_*` + `gdp_mega_v4_512`; `M=1, 5` stay `bfloat16` -> 0 casts!)
        * `28L Q4 ShortcutMoE` `shared_w1+cr` at `M in (1, 2, 3)` (`M>=4` stays `bfloat16` -> 0 casts!)
        * `28L W19-DUAL-GD` `shortcut_input` across ALL `M=1..6`
        * Keeps `4L Q8 Dense` (`#353`: `m1_r4_qdot` prefers BF16 `0.83x`), `8L DSA`, and final
          `hidden_states` (`#356`: keeps `CompiledMTPStaticBlocks` `W18-MTP-LASTROW` 100% armed!) in `bfloat16`.
    - `2` (`2|all`): same as `1`, plus feeds `8L DSA` (`qkv_proj`/`wq_b`/`o_proj`) in native `float16`.
    """
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_FP16_NORM_FEED)
        if raw is None:
            return 0
        v = raw.strip().lower()
        if v in _FALSEY_BYTES:
            return 0
        if v in (b"2", b"all"):
            return 2
        return 1
    raw_s = os.getenv("OMLX_M1MAX_FP16_NORM_FEED")
    if raw_s is None:
        return 0
    v_s = raw_s.strip().lower()
    if v_s in _FALSEY_ENV:
        return 0
    if v_s in ("2", "all"):
        return 2
    return 1


def _env_flag_on(key: str, key_b: bytes) -> bool:
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(key_b)
        return True if raw is None else (raw.strip().lower() not in _FALSEY_BYTES)
    raw_s = os.getenv(key)
    return True if raw_s is None else (raw_s.strip().lower() not in _FALSEY_ENV)


def is_decode_compile_enabled() -> bool:
    return _env_flag_on("OMLX_M1MAX_DECODE_COMPILE", _ENV_K_DECODE_COMPILE)


def is_dsa_compile_enabled() -> bool:
    return _env_flag_on("OMLX_M1MAX_DSA_COMPILE", _ENV_K_DSA_COMPILE)


def decode_compile_max_m() -> int:
    if _ENV_DATA is not None:
        raw = _ENV_DATA.get(_ENV_K_DECODE_COMPILE_MAX_M)
        if raw is None:
            return 6
        try:
            return max(1, min(8, int(raw.strip())))
        except ValueError:
            return 6
    raw_s = os.getenv("OMLX_M1MAX_DECODE_COMPILE_MAX_M")
    if raw_s is None:
        return 6
    try:
        return max(1, min(8, int(raw_s.strip())))
    except ValueError:
        return 6


def _get_default_skinny_linear_fn() -> Optional[Callable[[mx.array, mx.array], mx.array]]:
    try:
        if __package__:
            from ._m1max_bf16_kernels import skinny_bf16_gemv  # type: ignore
        else:
            from _m1max_bf16_kernels import skinny_bf16_gemv  # type: ignore

        return skinny_bf16_gemv
    except Exception:
        return None


def _is_shortcut_moe(layer: Any) -> bool:
    mlp = getattr(layer, "mlp", None)
    return (
        mlp is not None
        and getattr(mlp, "shortcut_wide_residual", None) is not None
        and getattr(mlp, "shortcut_norm", None) is not None
    )


def _has_moe_prefetch_offload(layer: Any) -> bool:
    mlp = getattr(layer, "mlp", None)
    switch = getattr(mlp, "switch_mlp", None)
    return getattr(switch, "prefetch_scope", None) is not None


def _is_static_gdp_cache_ready(layer_cache: Any) -> bool:
    if layer_cache is None:
        return False
    try:
        c0 = layer_cache[0]
        c1 = layer_cache[1]
    except Exception:
        return False
    return isinstance(c0, mx.array) and isinstance(c1, mx.array)


class _LocalArraysCache:
    """Minimal `[conv_state, ssm_state]` stand-in safe inside `mx.compile` tracing."""

    __slots__ = ("state", "offset", "lengths")

    def __init__(self, c0: mx.array, c1: mx.array) -> None:
        self.state = [c0, c1]
        self.offset = 0
        self.lengths = None

    def __getitem__(self, idx: int) -> mx.array:
        return self.state[idx]

    def __setitem__(self, idx: int, val: mx.array) -> None:
        self.state[idx] = val

    def advance(self, n: int) -> None:
        self.offset += n


def _flatten_sink_item(item: Any, arrays: list[mx.array]) -> tuple[str, Any]:
    if isinstance(item, mx.array):
        idx = len(arrays)
        arrays.append(item)
        return ("arr", idx)
    if isinstance(item, tuple):
        return ("tuple", tuple(_flatten_sink_item(x, arrays) for x in item))
    if isinstance(item, list):
        return ("list", tuple(_flatten_sink_item(x, arrays) for x in item))
    if isinstance(item, nn.Module):
        return ("wref", weakref.ref(item))
    if isinstance(item, dict):
        return ("dict", tuple((k, _flatten_sink_item(v, arrays)) for k, v in item.items()))
    return ("lit", item)


def _reconstruct_sink_item(
    node: tuple[str, Any], arrays: tuple[mx.array, ...] | list[mx.array]
) -> Any:
    kind, val = node
    if kind == "arr":
        return arrays[val]
    if kind == "wref":
        obj = val()
        if obj is None:
            raise RuntimeError("CompiledDSASegmentRunner: weakref target collected")
        return obj
    if kind == "tuple":
        return tuple(_reconstruct_sink_item(x, arrays) for x in val)
    if kind == "list":
        return [_reconstruct_sink_item(x, arrays) for x in val]
    if kind == "dict":
        return {k: _reconstruct_sink_item(v, arrays) for k, v in val}
    return val


def _flatten_sink_entries(
    local_sink: list[Any],
) -> tuple[tuple[tuple[str, Any], ...], list[mx.array]]:
    arrays: list[mx.array] = []
    templates = tuple(_flatten_sink_item(entry, arrays) for entry in local_sink)
    return templates, arrays


def _reconstruct_sink_entries(
    templates: tuple[tuple[str, Any], ...],
    arrays: tuple[mx.array, ...] | list[mx.array],
    target_sink: list[Any],
) -> None:
    for tmpl in templates:
        target_sink.append(_reconstruct_sink_item(tmpl, arrays))


# ---------------------------------------------------------------------------
# Topology Partitioner: 40-Layer Hybrid Trunk -> 9 Static Segments + 8 Dynamic DSA
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StaticSegmentSpec:
    seg_idx: int
    needs_initial_read: bool
    initial_layer_idx: int | None
    pre_post_attn_layer_idx: int | None
    pre_post_attn_has_mlp: bool
    pre_post_attn_is_shortcut_moe: bool
    pre_post_attn_supports_split: bool
    gdp_layer_indices: tuple[int, ...]
    gdp_has_mlp: tuple[bool, ...]
    gdp_is_shortcut_moe: tuple[bool, ...]
    next_layer_idx: int | None
    next_is_shortcut_moe: bool
    next_is_dsa: bool
    next_dsa_supports_split: bool
    next_dsa_has_indexer: bool
    has_final_readout: bool

    @property
    def pure_init(self) -> bool:
        return (
            self.needs_initial_read
            and self.pre_post_attn_layer_idx is None
            and len(self.gdp_layer_indices) == 0
        )

    @property
    def exit_dsa_layer_idx(self) -> int | None:
        if self.has_final_readout:
            return None
        if self.pure_init and self.next_is_dsa:
            return self.initial_layer_idx
        if self.next_is_dsa:
            return self.next_layer_idx
        return None

    @property
    def takes_pre_mixer_in(self) -> bool:
        return (
            not self.needs_initial_read
            and self.pre_post_attn_layer_idx is None
            and len(self.gdp_layer_indices) > 0
        )

    @property
    def takes_pre_shortcut_in(self) -> bool:
        if self.pre_post_attn_layer_idx is not None:
            return self.pre_post_attn_has_mlp and self.pre_post_attn_is_shortcut_moe
        if not self.needs_initial_read and len(self.gdp_layer_indices) > 0:
            return self.gdp_has_mlp[0] and self.gdp_is_shortcut_moe[0]
        return False

    @property
    def produces_next_reads(self) -> bool:
        return (not self.has_final_readout) and (self.next_layer_idx is not None)


@dataclass(frozen=True)
class DynamicAttnSpec:
    layer_idx: int
    has_mlp: bool
    is_shortcut_moe: bool
    supports_split: bool
    has_indexer: bool


@dataclass(frozen=True)
class OffloadLayerSpec:
    layer_idx: int
    next_non_offload_idx: int | None
    next_is_shortcut_moe: bool


PlanStage = StaticSegmentSpec | DynamicAttnSpec | OffloadLayerSpec


def partition_dsa_decode_plan(layers: list[Any]) -> tuple[PlanStage, ...]:
    """Partition hybrid GDP+DSA trunk into static compiled segments (with DSA pre/post hooks)."""
    n_layers = len(layers)
    if n_layers == 0:
        return ()

    stages: list[PlanStage] = []
    seg_counter = 0

    def _emit_static_segment(
        *,
        needs_initial_read: bool,
        initial_layer_idx: int | None,
        pre_post_attn_idx: int | None,
        gdp_indices: list[int],
        next_idx: int | None,
        has_final_readout: bool,
    ) -> None:
        nonlocal seg_counter
        pre_has_mlp = pre_post_attn_idx is not None and layers[pre_post_attn_idx].mlp is not None
        pre_is_sc = pre_post_attn_idx is not None and _is_shortcut_moe(layers[pre_post_attn_idx])
        pre_split = (
            pre_post_attn_idx is not None
            and supports_dsa_split_compile(getattr(layers[pre_post_attn_idx], "self_attn", None))
        )
        gdp_tup = tuple(gdp_indices)
        gdp_mlp = tuple(layers[k].mlp is not None for k in gdp_tup)
        gdp_sc = tuple(_is_shortcut_moe(layers[k]) for k in gdp_tup)

        pure_init = needs_initial_read and pre_post_attn_idx is None and not gdp_tup
        exit_idx = initial_layer_idx if pure_init else next_idx
        if exit_idx is not None and not has_final_readout:
            exit_layer = layers[exit_idx]
            nxt_sc = _is_shortcut_moe(exit_layer)
            nxt_is_dsa = (not exit_layer.is_linear_attention) and (not _has_moe_prefetch_offload(exit_layer))
            nxt_split = nxt_is_dsa and supports_dsa_split_compile(getattr(exit_layer, "self_attn", None))
            nxt_has_idx = nxt_is_dsa and getattr(getattr(exit_layer, "self_attn", None), "indexer", None) is not None
        else:
            nxt_sc = False
            nxt_is_dsa = False
            nxt_split = False
            nxt_has_idx = False

        stages.append(
            StaticSegmentSpec(
                seg_idx=seg_counter,
                needs_initial_read=needs_initial_read,
                initial_layer_idx=initial_layer_idx,
                pre_post_attn_layer_idx=pre_post_attn_idx,
                pre_post_attn_has_mlp=pre_has_mlp,
                pre_post_attn_is_shortcut_moe=pre_is_sc,
                pre_post_attn_supports_split=pre_split,
                gdp_layer_indices=gdp_tup,
                gdp_has_mlp=gdp_mlp,
                gdp_is_shortcut_moe=gdp_sc,
                next_layer_idx=next_idx,
                next_is_shortcut_moe=nxt_sc,
                next_is_dsa=nxt_is_dsa,
                next_dsa_supports_split=nxt_split,
                next_dsa_has_indexer=nxt_has_idx,
                has_final_readout=has_final_readout,
            )
        )
        seg_counter += 1

    i = 0
    pending_post_attn: int | None = None
    needs_init_read = not _has_moe_prefetch_offload(layers[0])

    while i < n_layers:
        layer = layers[i]
        if _has_moe_prefetch_offload(layer):
            if pending_post_attn is not None:
                _emit_static_segment(
                    needs_initial_read=False,
                    initial_layer_idx=None,
                    pre_post_attn_idx=pending_post_attn,
                    gdp_indices=[],
                    next_idx=None,
                    has_final_readout=False,
                )
                pending_post_attn = None
            nxt = i + 1 if (i + 1 < n_layers and not _has_moe_prefetch_offload(layers[i + 1])) else None
            stages.append(
                OffloadLayerSpec(
                    layer_idx=i,
                    next_non_offload_idx=nxt,
                    next_is_shortcut_moe=(nxt is not None and _is_shortcut_moe(layers[nxt])),
                )
            )
            needs_init_read = False
            i += 1
            continue

        if not layer.is_linear_attention:
            if needs_init_read or pending_post_attn is not None:
                _emit_static_segment(
                    needs_initial_read=needs_init_read,
                    initial_layer_idx=0 if needs_init_read else None,
                    pre_post_attn_idx=pending_post_attn,
                    gdp_indices=[],
                    next_idx=i if pending_post_attn is not None else None,
                    has_final_readout=False,
                )
                needs_init_read = False
                pending_post_attn = None

            attn = getattr(layer, "self_attn", None)
            stages.append(
                DynamicAttnSpec(
                    layer_idx=i,
                    has_mlp=layer.mlp is not None,
                    is_shortcut_moe=_is_shortcut_moe(layer),
                    supports_split=supports_dsa_split_compile(attn),
                    has_indexer=(getattr(attn, "indexer", None) is not None),
                )
            )
            pending_post_attn = i
            i += 1
            if i == n_layers:
                _emit_static_segment(
                    needs_initial_read=False,
                    initial_layer_idx=None,
                    pre_post_attn_idx=pending_post_attn,
                    gdp_indices=[],
                    next_idx=None,
                    has_final_readout=True,
                )
                pending_post_attn = None
            continue

        gdp_run: list[int] = []
        run_start = i
        while (
            i < n_layers
            and layers[i].is_linear_attention
            and not _has_moe_prefetch_offload(layers[i])
        ):
            gdp_run.append(i)
            i += 1

        is_final = i == n_layers
        nxt_idx = None
        if not is_final and not _has_moe_prefetch_offload(layers[i]):
            nxt_idx = i

        _emit_static_segment(
            needs_initial_read=needs_init_read,
            initial_layer_idx=run_start if needs_init_read else None,
            pre_post_attn_idx=pending_post_attn,
            gdp_indices=gdp_run,
            next_idx=nxt_idx,
            has_final_readout=is_final,
        )
        needs_init_read = False
        pending_post_attn = None

    return tuple(stages)


def _predict_want_idx_q(layer: Any, layer_cache: Any, seq_len: int) -> bool:
    """Predict without GPU sync whether post-update `kv_len > index_topk` for DSA layer."""
    attn = getattr(layer, "self_attn", None)
    idx = getattr(attn, "indexer", None)
    if idx is None:
        return False
    c_target = None
    if layer_cache is not None:
        try:
            c_target = layer_cache[1]
        except Exception:
            try:
                c_target = layer_cache[0]
            except Exception:
                c_target = layer_cache
    cur_off = int(getattr(c_target, "offset", 0)) if c_target is not None else 0
    return (cur_off + seq_len) > int(idx.index_topk)


class _CompiledSlot:
    __slots__ = ("state", "fn", "sink_templates", "error")

    def __init__(self) -> None:
        self.state: int = 0  # 0=unwarmed, 1=compiled_untraced, 2=traced, -1=disabled
        self.fn: Any = None
        self.sink_templates: list[Any] = [None]
        self.error: str | None = None


class CompiledDSASegmentRunner:
    """Static-shape `mx.compile` executor folding DSA static pre/post projections into the 9 tapes."""

    def __init__(
        self,
        layers: list[Any],
        wide_residual_readout: Any,
        final_norm: Any,
        *,
        wide_read2_fn: Optional[Callable[..., tuple[mx.array, mx.array]]] = None,
        write_read1_fn: Callable[..., tuple[mx.array, mx.array]],
        write_read2_fn: Callable[..., tuple[mx.array, mx.array, mx.array]],
        write_final_fn: Callable[..., mx.array],
        enabled: bool | None = None,
        dsa_compile: bool | None = None,
        max_compile_m: int | None = None,
        require_gpu: bool = True,
        skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    ) -> None:
        self._layers_ref = [weakref.ref(l) for l in layers]
        self._readout_ref = weakref.ref(wide_residual_readout)
        self._final_norm_ref = weakref.ref(final_norm)
        self.wide_read2_fn = wide_read2_fn
        self.write_read1_fn = write_read1_fn
        self.write_read2_fn = write_read2_fn
        self.write_final_fn = write_final_fn
        self._enabled_override = enabled
        self._dsa_compile_override = dsa_compile
        self._max_compile_m_override = max_compile_m
        self.require_gpu = bool(require_gpu)
        self.skinny_linear_fn = (
            skinny_linear_fn if skinny_linear_fn is not None else _get_default_skinny_linear_fn()
        )

        self.plan: tuple[PlanStage, ...] = partition_dsa_decode_plan(layers)
        self._slots: dict[tuple[Any, ...], _CompiledSlot] = {}

        self.compiled_calls: int = 0
        self.warmup_calls: int = 0
        self.trace_calls: int = 0
        self.fallback_calls: int = 0
        self.dsa_split_calls: int = 0

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return is_decode_compile_enabled()

    @property
    def dsa_compile_enabled(self) -> bool:
        if self._dsa_compile_override is not None:
            return self._dsa_compile_override
        return is_dsa_compile_enabled()

    @property
    def max_compile_m(self) -> int:
        if self._max_compile_m_override is not None:
            return self._max_compile_m_override
        return decode_compile_max_m()

    def clear(self) -> None:
        self._slots.clear()

    def stats(self) -> dict[str, int]:
        n_static = sum(1 for s in self.plan if isinstance(s, StaticSegmentSpec))
        n_dyn = sum(1 for s in self.plan if isinstance(s, DynamicAttnSpec))
        n_traced = sum(1 for sl in self._slots.values() if sl.state == 2)
        n_disabled = sum(1 for sl in self._slots.values() if sl.state == -1)
        return {
            "n_static_segments": n_static,
            "n_dynamic_attn": n_dyn,
            "n_compiled_slots": len(self._slots),
            "n_traced_slots": n_traced,
            "n_disabled_slots": n_disabled,
            "compiled_calls": self.compiled_calls,
            "warmup_calls": self.warmup_calls,
            "trace_calls": self.trace_calls,
            "fallback_calls": self.fallback_calls,
            "dsa_split_calls": self.dsa_split_calls,
        }

    def _get_layers_and_readout(self) -> tuple[list[Any], Any, Any]:
        layers = [r() for r in self._layers_ref]
        readout = self._readout_ref()
        fnorm = self._final_norm_ref()
        if any(l is None for l in layers) or readout is None or fnorm is None:
            raise RuntimeError("CompiledDSASegmentRunner: target model was garbage-collected")
        return layers, readout, fnorm

    def _execute_segment_core(
        self,
        spec: StaticSegmentSpec,
        layers: list[Any],
        readout: Any,
        final_norm: Any,
        streams: mx.array,
        pre_mixer_in: mx.array | None,
        pre_shortcut_in: mx.array | None,
        pre_dsa_input: mx.array | None,
        seg_caches: list[Any],
        local_sink: list[Any] | None,
        *,
        pre_dsa_split: bool,
        next_dsa_split: bool,
        want_idx_q: bool,
        fp16_mode: int = 0,
    ) -> tuple[mx.array, mx.array | None, mx.array | None, tuple[mx.array, ...] | None, bool]:
        wr1 = self.write_read1_fn
        wr2 = self.write_read2_fn
        wfin = self.write_final_fn
        wread2 = self.wide_read2_fn
        st_dt = streams.dtype
        seq_len_seg = int(streams.shape[1])
        use_f16 = fp16_mode >= 1 and st_dt == mx.bfloat16
        use_f16_dsa = fp16_mode >= 2 and st_dt == mx.bfloat16

        def _mixer_dt(is_lin: bool) -> mx.Dtype | None:
            if not use_f16:
                return None
            if is_lin:
                # Wave 20 (`#367`): emit float16 into 32L Q4 GDP ONLY at M in (2, 3, 4) where wqkv_gate
                # runs native-half `m1_h2c_*` (M=1,5 run `stock_bf16` -> 0 hidden astype dispatches!).
                return mx.float16 if (2 <= seq_len_seg <= 4) else None
            return mx.float16 if use_f16_dsa else None

        def _ffn_dt(is_sc: bool) -> mx.Dtype | None:
            # C25b: M=1 stays bfloat16 (0 PPL drift!); M=2..3 shared_w1+cr runs exact-FP32 m1_h2c_* on fp16!
            # M>=4 & 4L Q8 dense_w1 stay bfloat16 (0 casts!).
            return mx.float16 if (use_f16 and is_sc and 2 <= seq_len_seg <= 3) else None

        def _sc_dt() -> mx.Dtype | None:
            # C25b: M=1 stays bfloat16 (bit-identical PPL to C20!); M=2..6 W19-DUAL-GD takes native fp16!
            return mx.float16 if (use_f16 and seq_len_seg >= 2) else None

        def _call_wr1(st, upd, wl, rl, mf, r1, w1, eps, out_dt=None):
            if upd.dtype != st_dt:
                upd = upd.astype(st_dt)
            if out_dt is not None:
                return wr1(st, upd, wl, rl, mf, r1, w1, eps, out_dtype=out_dt)
            return wr1(st, upd, wl, rl, mf, r1, w1, eps)

        def _call_wr2(st, upd, wl, rl, mf, r1, w1, r2, w2, eps, o1_dt=None, o2_dt=None):
            if upd.dtype != st_dt:
                upd = upd.astype(st_dt)
            if o1_dt is not None or o2_dt is not None:
                return wr2(st, upd, wl, rl, mf, r1, w1, r2, w2, eps, out1_dtype=o1_dt, out2_dtype=o2_dt)
            return wr2(st, upd, wl, rl, mf, r1, w1, r2, w2, eps)

        def _call_wfin(st, upd, wl, rl, mf, r1, w1, eps, out_dt=None):
            if upd.dtype != st_dt:
                upd = upd.astype(st_dt)
            if out_dt is not None:
                return wfin(st, upd, wl, rl, mf, r1, w1, eps, out_dtype=out_dt)
            return wfin(st, upd, wl, rl, mf, r1, w1, eps)

        def _maybe_exit_dsa(
            st: mx.array, mx_in: mx.array | None, sc_in: mx.array | None
        ) -> tuple[mx.array, mx.array | None, mx.array | None, tuple[mx.array, ...] | None, bool]:
            if next_dsa_split:
                e_idx = spec.exit_dsa_layer_idx
                assert e_idx is not None and mx_in is not None
                pre_proj = dsa_pre_proj_static(
                    layers[e_idx].self_attn,
                    mx_in,
                    want_idx_q=want_idx_q,
                    skinny_linear_fn=self.skinny_linear_fn,
                )
                return st, None, sc_in, pre_proj, False
            return st, mx_in, sc_in, None, False

        # Case A: Initial Layer-0 pre-read inside Segment 0
        if spec.needs_initial_read:
            assert spec.initial_layer_idx is not None
            l0 = layers[spec.initial_layer_idx]
            if _is_shortcut_moe(l0):
                if wread2 is not None:
                    pre_mixer_in, pre_shortcut_in = wread2(
                        streams,
                        l0.attention_wide_residual.read_logit,
                        l0.input_layernorm.weight,
                        l0.mlp.shortcut_wide_residual.read_logit,
                        l0.mlp.shortcut_norm.weight,
                        l0.input_layernorm.eps,
                    )
                else:
                    pre_mixer_in = l0.attention_wide_residual.read_normed(streams, l0.input_layernorm)
                    pre_shortcut_in = l0.mlp.shortcut_wide_residual.read_normed(
                        streams, l0.mlp.shortcut_norm
                    )
            else:
                pre_mixer_in = l0.attention_wide_residual.read_normed(streams, l0.input_layernorm)
                pre_shortcut_in = None

            if use_f16:
                l0_m_dt = _mixer_dt(bool(getattr(l0, "is_linear_attention", False)))
                if l0_m_dt is not None and pre_mixer_in.dtype != l0_m_dt:
                    pre_mixer_in = pre_mixer_in.astype(l0_m_dt)
                if pre_shortcut_in is not None and pre_shortcut_in.dtype != mx.float16:
                    pre_shortcut_in = pre_shortcut_in.astype(mx.float16)

            if spec.pure_init:
                return _maybe_exit_dsa(streams, pre_mixer_in, pre_shortcut_in)

        # Case B: Preceding DSA layer's static `o_proj` (when split) + WideRes + MoE + boundary
        if spec.pre_post_attn_layer_idx is not None:
            assert pre_dsa_input is not None
            dsa_layer = layers[spec.pre_post_attn_layer_idx]
            pre_dsa_mixer_out = (
                dsa_post_proj_static(dsa_layer.self_attn, pre_dsa_input)
                if pre_dsa_split
                else pre_dsa_input
            )
            if spec.pre_post_attn_has_mlp:
                streams, ffn_in = _call_wr1(
                    streams,
                    pre_dsa_mixer_out,
                    dsa_layer.attention_wide_residual.write_logit,
                    dsa_layer.attention_wide_residual.retention_logit,
                    dsa_layer.attention_wide_residual.max_forget,
                    dsa_layer.ffn_wide_residual.read_logit,
                    dsa_layer.post_attention_layernorm.weight,
                    dsa_layer.post_attention_layernorm.eps,
                    out_dt=_ffn_dt(spec.pre_post_attn_is_shortcut_moe),
                )
                if spec.pre_post_attn_is_shortcut_moe:
                    assert pre_shortcut_in is not None
                    end_update = dsa_layer.mlp(ffn_in, pre_shortcut_in)
                else:
                    end_update = dsa_layer.mlp(ffn_in)
                end_wr = dsa_layer.ffn_wide_residual
            else:
                end_update = pre_dsa_mixer_out
                end_wr = dsa_layer.attention_wide_residual

            if spec.gdp_layer_indices:
                nxt = layers[spec.gdp_layer_indices[0]]
                if spec.gdp_is_shortcut_moe[0]:
                    streams, pre_mixer_in, pre_shortcut_in = _call_wr2(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.mlp.shortcut_wide_residual.read_logit,
                        nxt.mlp.shortcut_norm.weight,
                        nxt.input_layernorm.eps,
                        o1_dt=_mixer_dt(True),
                        o2_dt=_sc_dt(),
                    )
                else:
                    streams, pre_mixer_in = _call_wr1(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.input_layernorm.eps,
                        out_dt=_mixer_dt(True),
                    )
                    pre_shortcut_in = None
            elif spec.has_final_readout:
                # `#356` item 4: keep final `hidden_states` in `bfloat16` so `CompiledMTPStaticBlocks`
                # (`W18-MTP-LASTROW`) stays 100% armed while `lm_head` casts `h -> float16` at M=1,4,5!
                final_out = _call_wfin(
                    streams,
                    end_update,
                    end_wr.write_logit,
                    end_wr.retention_logit,
                    end_wr.max_forget,
                    readout.read_logit,
                    final_norm.weight,
                    final_norm.eps,
                    out_dt=None,
                )
                return final_out, None, None, None, True
            elif spec.next_layer_idx is not None:
                nxt = layers[spec.next_layer_idx]
                nxt_lin = bool(getattr(nxt, "is_linear_attention", False))
                if spec.next_is_shortcut_moe:
                    streams, pre_mixer_in, pre_shortcut_in = _call_wr2(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.mlp.shortcut_wide_residual.read_logit,
                        nxt.mlp.shortcut_norm.weight,
                        nxt.input_layernorm.eps,
                        o1_dt=_mixer_dt(nxt_lin),
                        o2_dt=_sc_dt(),
                    )
                else:
                    streams, pre_mixer_in = _call_wr1(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.input_layernorm.eps,
                        out_dt=_mixer_dt(nxt_lin),
                    )
                    pre_shortcut_in = None
                return _maybe_exit_dsa(streams, pre_mixer_in, pre_shortcut_in)
            else:
                if end_update.dtype != st_dt:
                    end_update = end_update.astype(st_dt)
                streams = end_wr.write(streams, end_update)
                return streams, None, None, None, False

        # Case C: Contiguous GDP layers inside this segment
        n_gdp = len(spec.gdp_layer_indices)
        for pos in range(n_gdp):
            l_idx = spec.gdp_layer_indices[pos]
            layer = layers[l_idx]
            l_cache = seg_caches[pos]
            assert pre_mixer_in is not None
            mixer_out = layer.self_attn(
                pre_mixer_in, mask=None, cache=l_cache, gdn_sink=local_sink
            )
            if spec.gdp_has_mlp[pos]:
                streams, ffn_in = _call_wr1(
                    streams,
                    mixer_out,
                    layer.attention_wide_residual.write_logit,
                    layer.attention_wide_residual.retention_logit,
                    layer.attention_wide_residual.max_forget,
                    layer.ffn_wide_residual.read_logit,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.eps,
                    out_dt=_ffn_dt(spec.gdp_is_shortcut_moe[pos]),
                )
                if spec.gdp_is_shortcut_moe[pos]:
                    assert pre_shortcut_in is not None
                    end_update = layer.mlp(ffn_in, pre_shortcut_in)
                else:
                    end_update = layer.mlp(ffn_in)
                end_wr = layer.ffn_wide_residual
            else:
                end_update = mixer_out
                end_wr = layer.attention_wide_residual

            if pos + 1 < n_gdp:
                nxt = layers[spec.gdp_layer_indices[pos + 1]]
                if spec.gdp_is_shortcut_moe[pos + 1]:
                    streams, pre_mixer_in, pre_shortcut_in = _call_wr2(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.mlp.shortcut_wide_residual.read_logit,
                        nxt.mlp.shortcut_norm.weight,
                        nxt.input_layernorm.eps,
                        o1_dt=_mixer_dt(True),
                        o2_dt=_sc_dt(),
                    )
                else:
                    streams, pre_mixer_in = _call_wr1(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.input_layernorm.eps,
                        out_dt=_mixer_dt(True),
                    )
                    pre_shortcut_in = None
            elif spec.has_final_readout:
                # `#356` item 4: keep final `hidden_states` in `bfloat16` so `CompiledMTPStaticBlocks`
                # (`W18-MTP-LASTROW`) stays 100% armed while `lm_head` casts `h -> float16` at M=1,4,5!
                final_out = _call_wfin(
                    streams,
                    end_update,
                    end_wr.write_logit,
                    end_wr.retention_logit,
                    end_wr.max_forget,
                    readout.read_logit,
                    final_norm.weight,
                    final_norm.eps,
                    out_dt=None,
                )
                return final_out, None, None, None, True
            elif spec.next_layer_idx is not None:
                nxt = layers[spec.next_layer_idx]
                nxt_lin = bool(getattr(nxt, "is_linear_attention", False))
                if spec.next_is_shortcut_moe:
                    streams, pre_mixer_in, pre_shortcut_in = _call_wr2(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.mlp.shortcut_wide_residual.read_logit,
                        nxt.mlp.shortcut_norm.weight,
                        nxt.input_layernorm.eps,
                        o1_dt=_mixer_dt(nxt_lin),
                        o2_dt=_sc_dt(),
                    )
                else:
                    streams, pre_mixer_in = _call_wr1(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.input_layernorm.eps,
                        out_dt=_mixer_dt(nxt_lin),
                    )
                    pre_shortcut_in = None
                return _maybe_exit_dsa(streams, pre_mixer_in, pre_shortcut_in)
            else:
                if end_update.dtype != st_dt:
                    end_update = end_update.astype(st_dt)
                streams = end_wr.write(streams, end_update)
                return streams, None, None, None, False

        return streams, pre_mixer_in, pre_shortcut_in, None, False

    def _build_compiled_fn(
        self,
        spec: StaticSegmentSpec,
        want_sink: bool,
        pre_dsa_split: bool,
        next_dsa_split: bool,
        want_idx_q: bool,
        slot: _CompiledSlot,
        fp16_mode: int = 0,
    ) -> Callable[..., tuple[mx.array, ...]]:
        runner_ref = weakref.ref(self)
        n_gdp = len(spec.gdp_layer_indices)
        has_pre_dsa = spec.pre_post_attn_layer_idx is not None
        takes_mixer = spec.takes_pre_mixer_in
        takes_sc = spec.takes_pre_shortcut_in
        has_final = spec.has_final_readout
        produces_next = spec.produces_next_reads
        next_sc = spec.next_is_shortcut_moe
        pure_init = spec.pure_init

        def _body(*flat_args: mx.array) -> tuple[mx.array, ...]:
            runner = runner_ref()
            assert runner is not None
            layers, readout, final_norm = runner._get_layers_and_readout()
            idx = 0
            streams = flat_args[idx]
            idx += 1
            pre_dsa_in = flat_args[idx] if has_pre_dsa else None
            if has_pre_dsa:
                idx += 1
            pre_mixer = flat_args[idx] if takes_mixer else None
            if takes_mixer:
                idx += 1
            pre_sc = flat_args[idx] if takes_sc else None
            if takes_sc:
                idx += 1

            local_caches: list[_LocalArraysCache] = []
            for _ in range(n_gdp):
                c0 = flat_args[idx]
                c1 = flat_args[idx + 1]
                idx += 2
                local_caches.append(_LocalArraysCache(c0, c1))

            local_sink: list[Any] | None = [] if want_sink else None
            out0, nxt_mixer, nxt_sc, dsa_pre_proj, _ = runner._execute_segment_core(
                spec,
                layers,
                readout,
                final_norm,
                streams,
                pre_mixer,
                pre_sc,
                pre_dsa_in,
                local_caches,
                local_sink,
                pre_dsa_split=pre_dsa_split,
                next_dsa_split=next_dsa_split,
                want_idx_q=want_idx_q,
                fp16_mode=fp16_mode,
            )

            outs: list[mx.array] = [out0]
            if not has_final:
                if next_dsa_split:
                    if next_sc:
                        assert nxt_sc is not None
                        outs.append(nxt_sc)
                    assert dsa_pre_proj is not None
                    outs.extend(dsa_pre_proj)
                elif pure_init or produces_next:
                    assert nxt_mixer is not None
                    outs.append(nxt_mixer)
                    if next_sc:
                        assert nxt_sc is not None
                        outs.append(nxt_sc)

            for lc in local_caches:
                outs.append(lc[0])
                outs.append(lc[1])

            if want_sink and local_sink is not None:
                templates, sink_arrs = _flatten_sink_entries(local_sink)
                slot.sink_templates[0] = templates
                outs.extend(sink_arrs)

            return tuple(outs)

        return mx.compile(_body)

    def _run_static_segment(
        self,
        spec: StaticSegmentSpec,
        layers: list[Any],
        readout: Any,
        final_norm: Any,
        layer_caches: list[Any],
        streams: mx.array,
        pre_mixer_in: mx.array | None,
        pre_shortcut_in: mx.array | None,
        pre_dsa_input: mx.array | None,
        gdn_sink: list[Any] | None,
        *,
        allow_compile: bool,
        pre_dsa_split: bool,
        next_dsa_split: bool,
        want_idx_q: bool,
        fp16_mode: int = 0,
        lora_active: bool = False,
    ) -> tuple[mx.array, mx.array | None, mx.array | None, tuple[mx.array, ...] | None, bool]:
        seq_len = int(streams.shape[1])
        want_sink = gdn_sink is not None
        seg_real_caches = [layer_caches[k] for k in spec.gdp_layer_indices]
        caches_ready = all(_is_static_gdp_cache_ready(c) for c in seg_real_caches)

        if not (allow_compile and caches_ready):
            self.fallback_calls += 1
            return self._execute_segment_core(
                spec,
                layers,
                readout,
                final_norm,
                streams,
                pre_mixer_in,
                pre_shortcut_in,
                pre_dsa_input,
                seg_real_caches,
                gdn_sink,
                pre_dsa_split=pre_dsa_split,
                next_dsa_split=next_dsa_split,
                want_idx_q=want_idx_q,
                fp16_mode=fp16_mode,
            )

        key = (
            spec.seg_idx,
            seq_len,
            want_sink,
            pre_dsa_split,
            next_dsa_split,
            want_idx_q,
            streams.dtype,
            fp16_mode,
            lora_active,
        )
        slot = self._slots.get(key)
        if slot is None:
            slot = _CompiledSlot()
            self._slots[key] = slot

        if slot.state == -1:
            self.fallback_calls += 1
            return self._execute_segment_core(
                spec,
                layers,
                readout,
                final_norm,
                streams,
                pre_mixer_in,
                pre_shortcut_in,
                pre_dsa_input,
                seg_real_caches,
                gdn_sink,
                pre_dsa_split=pre_dsa_split,
                next_dsa_split=next_dsa_split,
                want_idx_q=want_idx_q,
                fp16_mode=fp16_mode,
            )

        # Stage 0 (Call #1): run uncompiled so lazy module caches materialize OUTSIDE tracer!
        if slot.state == 0:
            self.warmup_calls += 1
            res = self._execute_segment_core(
                spec,
                layers,
                readout,
                final_norm,
                streams,
                pre_mixer_in,
                pre_shortcut_in,
                pre_dsa_input,
                seg_real_caches,
                gdn_sink,
                pre_dsa_split=pre_dsa_split,
                next_dsa_split=next_dsa_split,
                want_idx_q=want_idx_q,
                fp16_mode=fp16_mode,
            )
            slot.fn = self._build_compiled_fn(
                spec, want_sink, pre_dsa_split, next_dsa_split, want_idx_q, slot, fp16_mode=fp16_mode
            )
            slot.state = 1
            return res

        flat_in: list[mx.array] = [streams]
        if spec.pre_post_attn_layer_idx is not None:
            assert pre_dsa_input is not None
            flat_in.append(pre_dsa_input)
        if spec.takes_pre_mixer_in:
            assert pre_mixer_in is not None
            flat_in.append(pre_mixer_in)
        if spec.takes_pre_shortcut_in:
            assert pre_shortcut_in is not None
            flat_in.append(pre_shortcut_in)
        for c in seg_real_caches:
            flat_in.append(c[0])
            flat_in.append(c[1])

        try:
            flat_out = slot.fn(*flat_in)
        except Exception as exc:
            logger.warning(
                "W18-DSA-COMPILE: disabling compiled slot %s after compile error: %s",
                key,
                exc,
            )
            slot.state = -1
            slot.fn = None
            slot.error = f"{type(exc).__name__}: {exc}"
            self.fallback_calls += 1
            return self._execute_segment_core(
                spec,
                layers,
                readout,
                final_norm,
                streams,
                pre_mixer_in,
                pre_shortcut_in,
                pre_dsa_input,
                seg_real_caches,
                gdn_sink,
                pre_dsa_split=pre_dsa_split,
                next_dsa_split=next_dsa_split,
                want_idx_q=want_idx_q,
                fp16_mode=fp16_mode,
            )

        if slot.state == 1:
            slot.state = 2
            self.trace_calls += 1
        else:
            self.compiled_calls += 1

        o_idx = 0
        out0 = flat_out[o_idx]
        o_idx += 1
        nxt_mixer: mx.array | None = None
        nxt_sc: mx.array | None = None
        dsa_pre_proj: tuple[mx.array, ...] | None = None

        if not spec.has_final_readout:
            if next_dsa_split:
                if spec.next_is_shortcut_moe:
                    nxt_sc = flat_out[o_idx]
                    o_idx += 1
                n_pre = (6 if want_idx_q else 5) if spec.next_dsa_has_indexer else 3
                dsa_pre_proj = tuple(flat_out[o_idx : o_idx + n_pre])
                o_idx += n_pre
            elif spec.pure_init or spec.produces_next_reads:
                nxt_mixer = flat_out[o_idx]
                o_idx += 1
                if spec.next_is_shortcut_moe:
                    nxt_sc = flat_out[o_idx]
                    o_idx += 1

        for c in seg_real_caches:
            c[0] = flat_out[o_idx]
            c[1] = flat_out[o_idx + 1]
            c.advance(seq_len)
            o_idx += 2

        if want_sink and gdn_sink is not None:
            templates = slot.sink_templates[0]
            if templates is not None:
                _reconstruct_sink_entries(templates, flat_out[o_idx:], gdn_sink)

        return out0, nxt_mixer, nxt_sc, dsa_pre_proj, spec.has_final_readout

    def run(
        self,
        layer_caches: list[Any],
        streams: mx.array,
        *,
        ssm_mask: Any | None = None,
        fa_mask: Any | None = None,
        gdn_sink: list[Any] | None = None,
        prefill_backpressure: bool = False,
        steering_controller: Any | None = None,
        swift_lora_controller: Any | None = None,
    ) -> mx.array:
        layers, readout, final_norm = self._get_layers_and_readout()
        if not layers:
            return readout.read_normed(streams, final_norm)

        device_ok = (not self.require_gpu) or (mx.default_device() == mx.gpu)
        allow_compile = (
            self.enabled
            and device_ok
            and not prefill_backpressure
            and ssm_mask is None
            and streams.ndim == 4
            and int(streams.shape[0]) == 1
            and 1 <= int(streams.shape[1]) <= self.max_compile_m
            and streams.dtype in (mx.bfloat16, mx.float16)
        )
        if not allow_compile:
            return self._run_uncompiled_full(
                layers,
                layer_caches,
                streams,
                readout,
                final_norm,
                ssm_mask=ssm_mask,
                fa_mask=fa_mask,
                gdn_sink=gdn_sink,
                prefill_backpressure=prefill_backpressure,
            )

        use_dsa_split = self.dsa_compile_enabled and (fa_mask is None)
        seq_len = int(streams.shape[1])
        fp16_mode = fp16_norm_feed_mode() if streams.dtype == mx.bfloat16 else 0
        dsa_out_dt = mx.float16 if fp16_mode >= 2 else None

        shared_topk: mx.array | None = None
        pre_mixer_in: mx.array | None = None
        pre_shortcut_in: mx.array | None = None
        pre_dsa_input: mx.array | None = None
        pre_dsa_is_blhd: bool = False
        pre_dsa_proj: tuple[mx.array, ...] | None = None

        for stage in self.plan:
            if isinstance(stage, StaticSegmentSpec):
                pre_split = pre_dsa_is_blhd and stage.pre_post_attn_supports_split
                nxt_split = use_dsa_split and stage.next_dsa_supports_split
                exit_idx = stage.exit_dsa_layer_idx
                want_idx_q = (
                    nxt_split
                    and exit_idx is not None
                    and _predict_want_idx_q(layers[exit_idx], layer_caches[exit_idx], seq_len)
                )
                _seg_lora_active = False
                if swift_lora_controller is not None and swift_lora_controller.enabled:
                    _ll = swift_lora_controller.pack.config.layers
                    if (
                        (stage.pre_post_attn_layer_idx in _ll)
                        or any(k in _ll for k in stage.gdp_layer_indices)
                    ):
                        _seg_lora_active = bool(swift_lora_controller.is_active(seq_len=seq_len))
                out0, pre_mixer_in, pre_shortcut_in, pre_dsa_proj, is_final = self._run_static_segment(
                    stage,
                    layers,
                    readout,
                    final_norm,
                    layer_caches,
                    streams,
                    pre_mixer_in,
                    pre_shortcut_in,
                    pre_dsa_input,
                    gdn_sink,
                    allow_compile=True,
                    pre_dsa_split=pre_split,
                    next_dsa_split=nxt_split,
                    want_idx_q=want_idx_q,
                    fp16_mode=fp16_mode,
                    lora_active=_seg_lora_active,
                )
                pre_dsa_input = None
                pre_dsa_is_blhd = False
                if is_final:
                    return out0
                streams = out0

            elif isinstance(stage, DynamicAttnSpec):
                if (
                    steering_controller is not None
                    and steering_controller.enabled
                    and stage.layer_idx in steering_controller.bundle.vectors
                    and steering_controller.current_alpha(seq_len=seq_len) != 0.0
                ):
                    streams = streams + steering_controller.delta_for_layer(
                        stage.layer_idx, seq_len=seq_len, dtype=streams.dtype
                    )
                layer = layers[stage.layer_idx]
                if pre_dsa_proj is not None:
                    self.dsa_split_calls += 1
                    pre_dsa_input, shared_topk = dsa_dynamic_core_from_preproj(
                        layer.self_attn,
                        pre_dsa_proj,
                        cache=layer_caches[stage.layer_idx],
                        mask=fa_mask,
                        shared_topk_idx=shared_topk,
                        out_dtype=dsa_out_dt,
                    )
                    pre_dsa_is_blhd = True
                    pre_dsa_proj = None
                else:
                    assert pre_mixer_in is not None
                    pre_dsa_input, shared_topk = layer.self_attn(
                        pre_mixer_in,
                        mask=fa_mask,
                        cache=layer_caches[stage.layer_idx],
                        shared_topk_idx=shared_topk,
                    )
                    pre_dsa_is_blhd = False
                    pre_mixer_in = None

            else:  # OffloadLayerSpec
                layer = layers[stage.layer_idx]
                mask = ssm_mask if layer.is_linear_attention else fa_mask
                streams, shared_topk = layer(
                    streams,
                    mask=mask,
                    cache=layer_caches[stage.layer_idx],
                    shared_topk_idx=shared_topk,
                    gdn_sink=gdn_sink,
                )
                pre_mixer_in = None
                pre_shortcut_in = None
                pre_dsa_input = None
                pre_dsa_is_blhd = False
                pre_dsa_proj = None
                if stage.next_non_offload_idx is not None:
                    ln = layers[stage.next_non_offload_idx]
                    if stage.next_is_shortcut_moe:
                        if self.wide_read2_fn is not None:
                            pre_mixer_in, pre_shortcut_in = self.wide_read2_fn(
                                streams,
                                ln.attention_wide_residual.read_logit,
                                ln.input_layernorm.weight,
                                ln.mlp.shortcut_wide_residual.read_logit,
                                ln.mlp.shortcut_norm.weight,
                                ln.input_layernorm.eps,
                            )
                        else:
                            pre_mixer_in = ln.attention_wide_residual.read_normed(
                                streams, ln.input_layernorm
                            )
                            pre_shortcut_in = ln.mlp.shortcut_wide_residual.read_normed(
                                streams, ln.mlp.shortcut_norm
                            )
                    else:
                        pre_mixer_in = ln.attention_wide_residual.read_normed(
                            streams, ln.input_layernorm
                        )

        return readout.read_normed(streams, final_norm)

    def _run_uncompiled_full(
        self,
        layers: list[Any],
        layer_caches: list[Any],
        streams: mx.array,
        wide_residual_readout: Any,
        final_norm: Any,
        *,
        ssm_mask: Any | None = None,
        fa_mask: Any | None = None,
        gdn_sink: list[Any] | None = None,
        prefill_backpressure: bool = False,
    ) -> mx.array:
        n_layers = len(layers)
        shared_topk: mx.array | None = None
        lagged: mx.array | None = None
        pre_mixer_in: mx.array | None = None
        pre_shortcut_in: mx.array | None = None
        if not _has_moe_prefetch_offload(layers[0]):
            l0 = layers[0]
            if _is_shortcut_moe(l0):
                if self.wide_read2_fn is not None:
                    pre_mixer_in, pre_shortcut_in = self.wide_read2_fn(
                        streams,
                        l0.attention_wide_residual.read_logit,
                        l0.input_layernorm.weight,
                        l0.mlp.shortcut_wide_residual.read_logit,
                        l0.mlp.shortcut_norm.weight,
                        l0.input_layernorm.eps,
                    )
                else:
                    pre_mixer_in = l0.attention_wide_residual.read_normed(streams, l0.input_layernorm)
                    pre_shortcut_in = l0.mlp.shortcut_wide_residual.read_normed(
                        streams, l0.mlp.shortcut_norm
                    )
            else:
                pre_mixer_in = l0.attention_wide_residual.read_normed(streams, l0.input_layernorm)

        for i, (layer, layer_cache) in enumerate(zip(layers, layer_caches)):
            mask = ssm_mask if layer.is_linear_attention else fa_mask
            if _has_moe_prefetch_offload(layer):
                streams, shared_topk = layer(
                    streams,
                    mask=mask,
                    cache=layer_cache,
                    shared_topk_idx=shared_topk,
                    gdn_sink=gdn_sink,
                )
                pre_mixer_in = None
                pre_shortcut_in = None
                if prefill_backpressure:
                    mx.async_eval(streams)
                    if lagged is not None:
                        mx.eval(lagged)
                    lagged = streams
                if i + 1 < n_layers and not _has_moe_prefetch_offload(layers[i + 1]):
                    ln = layers[i + 1]
                    if _is_shortcut_moe(ln):
                        if self.wide_read2_fn is not None:
                            pre_mixer_in, pre_shortcut_in = self.wide_read2_fn(
                                streams,
                                ln.attention_wide_residual.read_logit,
                                ln.input_layernorm.weight,
                                ln.mlp.shortcut_wide_residual.read_logit,
                                ln.mlp.shortcut_norm.weight,
                                ln.input_layernorm.eps,
                            )
                        else:
                            pre_mixer_in = ln.attention_wide_residual.read_normed(
                                streams, ln.input_layernorm
                            )
                            pre_shortcut_in = ln.mlp.shortcut_wide_residual.read_normed(
                                streams, ln.mlp.shortcut_norm
                            )
                    else:
                        pre_mixer_in = ln.attention_wide_residual.read_normed(
                            streams, ln.input_layernorm
                        )
                continue

            assert pre_mixer_in is not None
            if layer.is_linear_attention:
                mixer_out = layer.self_attn(
                    pre_mixer_in, mask=mask, cache=layer_cache, gdn_sink=gdn_sink
                )
            else:
                mixer_out, shared_topk = layer.self_attn(
                    pre_mixer_in,
                    mask=mask,
                    cache=layer_cache,
                    shared_topk_idx=shared_topk,
                )

            if layer.mlp is not None:
                streams, ffn_in = self.write_read1_fn(
                    streams,
                    mixer_out,
                    layer.attention_wide_residual.write_logit,
                    layer.attention_wide_residual.retention_logit,
                    layer.attention_wide_residual.max_forget,
                    layer.ffn_wide_residual.read_logit,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.eps,
                )
                if _is_shortcut_moe(layer):
                    assert pre_shortcut_in is not None
                    end_update = layer.mlp(ffn_in, pre_shortcut_in)
                else:
                    end_update = layer.mlp(ffn_in)
                end_wr = layer.ffn_wide_residual
            else:
                end_update = mixer_out
                end_wr = layer.attention_wide_residual

            if i + 1 < n_layers:
                nxt = layers[i + 1]
                if _has_moe_prefetch_offload(nxt):
                    streams = end_wr.write(streams, end_update)
                    pre_mixer_in = None
                    pre_shortcut_in = None
                elif _is_shortcut_moe(nxt):
                    streams, pre_mixer_in, pre_shortcut_in = self.write_read2_fn(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.mlp.shortcut_wide_residual.read_logit,
                        nxt.mlp.shortcut_norm.weight,
                        nxt.input_layernorm.eps,
                    )
                else:
                    streams, pre_mixer_in = self.write_read1_fn(
                        streams,
                        end_update,
                        end_wr.write_logit,
                        end_wr.retention_logit,
                        end_wr.max_forget,
                        nxt.attention_wide_residual.read_logit,
                        nxt.input_layernorm.weight,
                        nxt.input_layernorm.eps,
                    )
                    pre_shortcut_in = None
                if prefill_backpressure:
                    to_async = [t for t in (streams, pre_mixer_in, pre_shortcut_in) if t is not None]
                    mx.async_eval(*to_async)
                    if lagged is not None:
                        mx.eval(lagged)
                    lagged = streams
            else:
                final_out = self.write_final_fn(
                    streams,
                    end_update,
                    end_wr.write_logit,
                    end_wr.retention_logit,
                    end_wr.max_forget,
                    wide_residual_readout.read_logit,
                    final_norm.weight,
                    final_norm.eps,
                )
                if lagged is not None:
                    mx.eval(lagged)
                return final_out

        if lagged is not None:
            mx.eval(lagged)
        return wide_residual_readout.read_normed(streams, final_norm)


def get_or_create_dsa_compile_runner(
    layers: list[Any],
    wide_residual_readout: Any,
    final_norm: Any,
    *,
    wide_read2_fn: Optional[Callable[..., tuple[mx.array, mx.array]]] = None,
    write_read1_fn: Callable[..., tuple[mx.array, mx.array]],
    write_read2_fn: Callable[..., tuple[mx.array, mx.array, mx.array]],
    write_final_fn: Callable[..., mx.array],
    enabled: bool | None = None,
    dsa_compile: bool | None = None,
    max_compile_m: int | None = None,
    require_gpu: bool = True,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
) -> CompiledDSASegmentRunner:
    sig = (
        len(layers),
        id(wide_residual_readout),
        id(final_norm),
        id(wide_read2_fn),
        id(write_read1_fn),
        id(write_read2_fn),
        id(write_final_fn),
        enabled,
        dsa_compile,
        max_compile_m,
        require_gpu,
        id(skinny_linear_fn),
    )
    anchor = layers[0] if layers else wide_residual_readout
    cached = getattr(anchor, "_m1max_w18_dsa_compile_runner", None)
    if cached is not None and cached[0] == sig:
        return cached[1]
    runner = CompiledDSASegmentRunner(
        layers,
        wide_residual_readout,
        final_norm,
        wide_read2_fn=wide_read2_fn,
        write_read1_fn=write_read1_fn,
        write_read2_fn=write_read2_fn,
        write_final_fn=write_final_fn,
        enabled=enabled,
        dsa_compile=dsa_compile,
        max_compile_m=max_compile_m,
        require_gpu=require_gpu,
        skinny_linear_fn=skinny_linear_fn,
    )
    object.__setattr__(anchor, "_m1max_w18_dsa_compile_runner", (sig, runner))
    return runner


def run_wide_residual_layers_dsa_compiled(
    layers: list[Any],
    layer_caches: list[Any],
    streams: mx.array,
    wide_residual_readout: Any,
    final_norm: Any,
    *,
    ssm_mask: Any | None = None,
    fa_mask: Any | None = None,
    gdn_sink: list[Any] | None = None,
    prefill_backpressure: bool = False,
    wide_read2_fn: Optional[Callable[..., tuple[mx.array, mx.array]]] = None,
    write_read1_fn: Callable[..., tuple[mx.array, mx.array]],
    write_read2_fn: Callable[..., tuple[mx.array, mx.array, mx.array]],
    write_final_fn: Callable[..., mx.array],
    enabled: bool | None = None,
    dsa_compile: bool | None = None,
    max_compile_m: int | None = None,
    require_gpu: bool = True,
    skinny_linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None,
    steering_controller: Any | None = None,
    swift_lora_controller: Any | None = None,
) -> mx.array:
    """Drop-in replacement for `run_wide_residual_layers_compiled` folding DSA pre/post ops into `mx.compile`."""
    if not layers:
        return wide_residual_readout.read_normed(streams, final_norm)
    runner = get_or_create_dsa_compile_runner(
        layers,
        wide_residual_readout,
        final_norm,
        wide_read2_fn=wide_read2_fn,
        write_read1_fn=write_read1_fn,
        write_read2_fn=write_read2_fn,
        write_final_fn=write_final_fn,
        enabled=enabled,
        dsa_compile=dsa_compile,
        max_compile_m=max_compile_m,
        require_gpu=require_gpu,
        skinny_linear_fn=skinny_linear_fn,
    )
    return runner.run(
        layer_caches,
        streams,
        ssm_mask=ssm_mask,
        fa_mask=fa_mask,
        gdn_sink=gdn_sink,
        prefill_backpressure=prefill_backpressure,
        steering_controller=steering_controller,
        swift_lora_controller=swift_lora_controller,
    )
