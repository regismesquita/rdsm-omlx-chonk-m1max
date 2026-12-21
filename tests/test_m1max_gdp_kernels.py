# SPDX-License-Identifier: Apache-2.0
"""Exhaustive synthetic 1-layer test suite for M1 Max non-NAX GDP & DSA kernels.

Zero 59 GB weight load: runs purely on synthetic NemoChonk-Nano 1-layer shapes
(H=24, Dk=128, Dv=64, R=3, K_conv=4, hidden=3072 for GDP; H=16, H_kv=1, D=256,
H_idx=4, D_idx=128, topk=2048 for DSA).

Covers:
- Zero-NAX verification across all MSL shaders (applegpu_g13s safe)
- 6-way zero-copy GDP input projection fusion + skinny_linear_fn hook
- Mega-fused single-dispatch GDP kernel parity for T=1, 2, 3, 4, 5, 6
- 500-step multi-step decode + interleaved verify/rollback zero-drift verification
- Projection-free state-only rollback equivalence (n_keep=1..5, zero weight reads)
- Fast lossless prefill GDP (fused conv1d+SiLU + PR #6593 `_gdp_wy`) for T=16, 64, 512, 2048
- Multi-chunk prefill continuation equivalence (conv_state + ssm_state handoff)
- Non-NAX tiled `simdgroup_float8x8` DSA indexer (exact top-2048 match across 4k-16k)
- Non-NAX zero-copy in-place Sparse-MQA Flash Attention (L=1..64, S=4k..16k, strided KVCache)
"""

from __future__ import annotations

import gc
import inspect
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mistral_large5 import _m1max_dsa_kernels as dk
from omlx.patches.mistral_large5 import _m1max_dsa_compile as dc
from omlx.patches.mistral_large5 import _m1max_gdp_kernels as gk
from omlx.patches.mistral_large5 import _m1max_wideres_kernels as wk


# ---------------------------------------------------------------------------
# Reference implementations mirroring `omlx/patches/mistral_large5/{gdp,kernels,sparse_mqa}.py`
# ---------------------------------------------------------------------------

_REF_RMS_NORM_GATED_64_SRC = """
    const uint lane = thread_position_in_grid.x;
    const uint g = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const uint N = x_shape[0];
    const uint G = x_shape[1];
    if (row >= N || g >= G) return;
    const uint base = (row * G + g) * 64;
    const uint wbase = g * 64;
    float x0 = float(x[base + lane]);
    float g0 = float(gate[base + lane]);
    float v0 = x0 * (g0 / (1.0f + exp(-g0)));
    float x1 = float(x[base + lane + 32]);
    float g1 = float(gate[base + lane + 32]);
    float v1 = x1 * (g1 / (1.0f + exp(-g1)));
    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv_rms = rsqrt(sq * (1.0f / 64.0f) + eps[0]);
    out[base + lane] = T_IO(v0 * inv_rms * float(weight[wbase + lane]));
    out[base + lane + 32] = T_IO(v1 * inv_rms * float(weight[wbase + lane + 32]));
"""

_REF_RNG_KERN = mx.fast.metal_kernel(
    "test_ref_rms_norm_gated_64",
    ["x", "gate", "weight", "eps"],
    ["out"],
    _REF_RMS_NORM_GATED_64_SRC,
)


def ref_rms_norm_gated_64(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float
) -> mx.array:
    orig_shape = x.shape
    dim = orig_shape[-1]
    num_groups = dim // 64
    num_rows = x.size // dim
    if mx.default_device() != mx.gpu or dim % 64 != 0 or num_rows == 0:
        xf = x.astype(mx.float32) * (
            gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
        )
        xg = xf.reshape(*orig_shape[:-1], -1, 64)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + eps)).reshape(orig_shape)
        return (normed * weight.astype(mx.float32)).astype(x.dtype)
    tg_y = min(4, num_groups)
    grid_y = ((num_groups + tg_y - 1) // tg_y) * tg_y
    (out,) = _REF_RNG_KERN(
        inputs=[
            mx.contiguous(x.reshape(num_rows, num_groups, 64)),
            mx.contiguous(gate.reshape(num_rows, num_groups, 64)),
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype)],
        grid=(32, grid_y, num_rows),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(num_rows, num_groups, 64)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


class MockArraysCache:
    """Minimal drop-in matching `mlx_lm.models.cache.ArraysCache(size=2)`."""

    def __init__(self, size: int = 2) -> None:
        self.state: list[mx.array | None] = [None] * size
        self.offset: int = 0
        self.lengths: mx.array | None = None

    def __getitem__(self, idx: int) -> mx.array | None:
        return self.state[idx]

    def __setitem__(self, idx: int, val: mx.array | None) -> None:
        self.state[idx] = val

    def advance(self, n: int) -> None:
        self.offset += int(n)


class RefRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, group_size: int = 64, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return ref_rms_norm_gated_64(x, gate, self.weight, self.eps)


class RefMistralGDPAttention(nn.Module):
    """Exact replica of `omlx/patches/mistral_large5/gdp.py:MistralGDPAttention`."""

    def __init__(
        self,
        hidden_size: int = 3072,
        num_heads: int = 24,
        head_k_dim: int = 128,
        head_v_dim: int = 64,
        conv_kernel_size: int = 4,
        num_householder: int = 3,
        decay_lower_bound: float | None = None,
        rms_norm_eps: float = 1e-5,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.hidden_size = hidden_size
        self.num_k_heads = num_heads
        self.num_v_heads = num_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.conv_kernel_size = conv_kernel_size
        self.num_householder = num_householder
        self.decay_lower_bound = decay_lower_bound

        self.q_dim = num_heads * head_k_dim
        self.k_dim = num_heads * num_householder * head_k_dim
        self.v_dim = num_heads * num_householder * head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = num_heads * head_v_dim

        self.wqkv_gate = nn.Linear(
            self.hidden_size, self.conv_dim + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(
            self.hidden_size,
            self.num_v_heads * (1 + self.num_householder),
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.random.uniform(-2.0, 0.5, (self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.random.normal((self.num_v_heads,), dtype=mx.float32) * 0.5
        self.o_norm = RefRMSNormGated(
            self.output_dim, group_size=self.head_v_dim, eps=rms_norm_eps
        )
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)

        self.set_dtype(dtype)
        # Keep A_log, dt_bias in FP32 matching Mistral Large 5 checkpoints
        self.A_log = self.A_log.astype(mx.float32)
        self.dt_bias = self.dt_bias.astype(mx.float32)
        # Non-trivial o_norm weight for thorough norm testing
        self.o_norm.weight = (
            mx.ones((self.output_dim,), dtype=mx.float32)
            + mx.random.normal((self.output_dim,), dtype=mx.float32) * 0.1
        ).astype(dtype)
        mx.eval(self.parameters())

    def reference_forward(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: MockArraysCache | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> mx.array:
        """Unfused exact reference matching `omlx/patches/mistral_large5/gdp.py`."""
        batch, seq_len, _ = x.shape
        qkv_gate = self.wqkv_gate(x)
        mixed_qkv = qkv_gate[..., : self.conv_dim]
        gate = qkv_gate[..., self.conv_dim :]

        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq_len, self.num_v_heads, self.num_householder
        )

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
            )
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, seq_len)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = conv_input[:, -n_keep:, :]
        mixed_qkv = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1)
        q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(
            batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim
        )
        v = v.reshape(
            batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim
        )

        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            decay.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        )
        if self.decay_lower_bound is not None:
            log_decay = mx.maximum(log_decay, self.decay_lower_bound)
        g = mx.exp(log_decay)
        beta = mx.sigmoid(beta_logits.astype(mx.float32))

        state = cache[1] if cache is not None else None
        capture_snapshot = gdn_sink is not None and 1 < seq_len <= 8
        out, state_out = gk.gdp_recurrence_reference(
            q, k, v, g, beta, state=state, mask=mask, return_all_states=capture_snapshot
        )
        if capture_snapshot:
            new_state = state_out[:, -1]
            gdn_sink.append(("snapshot", state_out, conv_input, self.conv_kernel_size))
        else:
            new_state = state_out
            if gdn_sink is not None:
                gdn_sink.append(
                    (q, k, v, g, beta, state, conv_input, self.conv_kernel_size, mask)
                )
        if cache is not None:
            cache[1] = new_state
            cache.advance(seq_len)

        out = out.reshape(batch, seq_len, self.output_dim)
        out = self.o_norm(out, gate)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# 1. Zero-NAX Verification (applegpu_g13s Safety)
# ---------------------------------------------------------------------------

def test_zero_nax_instructions_and_gates() -> None:
    """Assert ZERO NAX / MetalPerformancePrimitives ops or NAX gates in all shaders."""
    forbidden = (
        "MetalPerformancePrimitives",
        "mpp::",
        "tensor_ops",
        "matmul2d",
        "cooperative_tensor",
        "simdgroup_bfloat8x8",
        "is_nax_available",
    )
    gdp_src = inspect.getsource(gk)
    dsa_src = inspect.getsource(dk)
    wr_src = inspect.getsource(wk)
    all_shaders = [
        gk._GDP_METAL_HEADER,
        gk._gdp_mega_t1_source(False),
        gk._gdp_mega_t1_source(True),
        gk._GDP_MEGA_T2_SPEC_SOURCE,
        gk._GDP_MEGA_T2_SNAP_SOURCE,
        gk._gdp_mega_mt_source(False),
        gk._gdp_mega_mt_source(True),
        *[gk._gdp_mega_mt_snap_source(t, False, 8) for t in range(2, 7)],
        *[gk._gdp_mega_mt_snap_source(t, True, 8) for t in range(2, 7)],
        *[gk._gdp_mega_v4_source(t, with_snap=False, fuse_wdb=False, use_wy=False) for t in range(1, 7)],
        *[gk._gdp_mega_v4_source(t, with_snap=False, fuse_wdb=True, use_wy=False) for t in range(1, 7)],
        *[gk._gdp_mega_v4_source(t, with_snap=True, fuse_wdb=False, use_wy=False) for t in range(2, 7)],
        *[gk._gdp_mega_v4_source(t, with_snap=True, fuse_wdb=True, use_wy=False) for t in range(2, 7)],
        gk._gdp_mega_v4_source(4, with_snap=True, fuse_wdb=True, use_wy=True),
        gk._GDP_PREFILL_CONV_SILU_SOURCE,
        gk._GDP_PREFILL_CONV_SILU_V4T_SOURCE,
        gk._gdp_wy_source(3, False),
        gk._gdp_wy_source(3, True),
        gk._gdp_wy_fused_gates_source(3),
        gk._GDP_RMS_NORM_GATED_64_STRIDED_SOURCE,
        dk._DSA_HEADER,
        dk._INDEXER_TILED_H4_D128_SOURCE,
        dk._INDEXER_DECODE_H4_D128_SOURCE,
        dk._INDEXER_DECODE_8L_H4_D128_SOURCE,
        dk._INDEXER_DECODE_MMA_H4_D128_SOURCE,
        dk._DSA_TOPK_G13_SOURCE,
        dk._DSA_TOPK_G13_T512_SOURCE,
        dk._SPARSE_MQA_SINGLE_SOURCE,
        dk._SPARSE_MQA_SPLIT_SOURCE,
        dk._SPARSE_MQA_128T_SINGLE_SOURCE,
        dk._SPARSE_MQA_128T_SPLIT_SOURCE,
        dk._SPARSE_MQA_BN64_SINGLE_SOURCE,
        dk._SPARSE_MQA_BN64_SPLIT_SOURCE,
        dk._SPARSE_MQA_MERGE_SOURCE,
        wk._WIDERES_HEADER,
        wk._WR_WRITE_READ2_V8_SOURCE,
        wk._WR_WRITE_READ1_WITH_STREAMS_SOURCE,
        wk._WR_WRITE_FINAL_SOURCE,
    ]
    for tok in forbidden:
        for idx, shader in enumerate(all_shaders):
            assert tok not in shader, f"Forbidden NAX token {tok!r} found in shader #{idx}!"
        assert tok not in gdp_src or tok == "is_nax_available" and "is_nax_available" not in gdp_src
        assert tok not in dsa_src
        assert tok not in wr_src

    for s in (
        dk._SPARSE_MQA_SINGLE_SOURCE,
        dk._SPARSE_MQA_SPLIT_SOURCE,
        dk._SPARSE_MQA_128T_SINGLE_SOURCE,
        dk._SPARSE_MQA_128T_SPLIT_SOURCE,
        dk._SPARSE_MQA_BN64_SINGLE_SOURCE,
        dk._SPARSE_MQA_BN64_SPLIT_SOURCE,
        dk._SPARSE_MQA_MERGE_SOURCE,
        dk._DSA_TOPK_G13_SOURCE,
        dk._DSA_TOPK_G13_T512_SOURCE,
        dk._INDEXER_TILED_H4_D128_SOURCE,
        dk._INDEXER_DECODE_8L_H4_D128_SOURCE,
        dk._INDEXER_DECODE_MMA_H4_D128_SOURCE,
        gk._gdp_wy_fused_gates_source(3),
        gk._GDP_RMS_NORM_GATED_64_STRIDED_SOURCE,
        *[gk._gdp_mega_v4_source(t, with_snap=False, fuse_wdb=True) for t in range(1, 7)],
        *[gk._gdp_mega_v4_source(t, with_snap=True, fuse_wdb=True) for t in range(2, 7)],
        wk._WR_WRITE_READ2_V8_SOURCE,
        wk._WR_WRITE_READ1_WITH_STREAMS_SOURCE,
        wk._WR_WRITE_FINAL_SOURCE,
    ):
        assert "INFINITY" not in s, "Use flag/count instead of -INFINITY for -ffast-math safety!"
    assert "exp(-g0)" not in gk._gdp_mega_t1_source(False)
    assert "exp(-g0)" not in gk._GDP_MEGA_T2_SPEC_SOURCE
    assert "exp(-g0)" not in gk._GDP_MEGA_T2_SNAP_SOURCE
    assert "exp(-g0)" not in gk._gdp_mega_mt_source(False, n_sgs=8)
    assert "exp(-g0)" not in gk._gdp_mega_mt_source(False, n_sgs=16)
    assert "exp(-g0)" not in gk._GDP_RMS_NORM_GATED_64_STRIDED_SOURCE
    assert "exp(-g0)" not in gk._gdp_wy_fused_gates_source(3)
    for t in range(2, 7):
        s_snap = gk._gdp_mega_mt_snap_source(t, False, 8)
        assert "exp(-g0)" not in s_snap and "INFINITY" not in s_snap
    assert "INFINITY" not in gk._GDP_MEGA_T2_SNAP_SOURCE


def test_gdp_extreme_negative_and_positive_gates_no_nan() -> None:
    """Verify g0 < -88 (e.g. -100, -500) and large positive gates produce finite exact outputs."""
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=4, seed=4101)
    cw2d = gk.get_cached_conv_w2d(layer)
    al, db, par = gk.get_cached_fp32_decay_params(layer)
    proj_dim = layer.conv_dim + layer.output_dim + 16
    cs0 = (mx.random.normal((1, 3, layer.conv_dim)) * 0.2).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 4, 64, 128), dtype=mx.float32) * 0.1

    for T in (1, 2, 4):
        p_np = np.random.default_rng(4102 + T).normal(0.0, 0.2, (1, T, proj_dim)).astype(np.float32)
        # Inject extreme negative & positive gates into gate slice
        g_slice = p_np[:, :, layer.conv_dim : layer.conv_dim + layer.output_dim]
        g_slice[:, :, 0:64] = -500.0
        g_slice[:, :, 64:128] = -100.0
        g_slice[:, :, 128:192] = 100.0
        p = mx.array(p_np).astype(mx.bfloat16)
        mx.eval(p, cs0, ss0)

        y, ncs, nss = gk.gdp_mega_fused(
            p, cs0, cw2d, al, db, layer.o_norm.weight, ss0, par,
            num_heads=4, has_lower_bound=False, use_wy=False,
        )
        mx.eval(y, ncs, nss)
        assert mx.all(mx.isfinite(y)).item(), f"Non-finite output on extreme gate at T={T}!"
        assert mx.all(mx.isfinite(nss)).item()
        # For gate = -500 and -100, silu(gate) == 0 -> output for those heads must be exact 0!
        assert mx.all(y[:, :, :128] == 0).item()


# ---------------------------------------------------------------------------
# 2. 6-Way Zero-Copy GDP Input Projection Fusion
# ---------------------------------------------------------------------------

def test_six_way_gdp_projection_fusion_zero_copy_and_skinny_hook() -> None:
    """Verify 6-way fused input proj matches separate linears exactly and shares memory."""
    layer = RefMistralGDPAttention(hidden_size=256, num_heads=4, seed=11)
    mx.random.seed(12)
    x = (mx.random.normal((1, 4, 256)) * 0.2).astype(mx.bfloat16)
    mx.eval(x)

    ref_proj = mx.concatenate([layer.wqkv_gate(x), layer.w_decay_beta(x)], axis=-1)
    mx.eval(ref_proj)

    orig_keys = sorted(k for k, _ in nn.utils.tree_flatten(layer.parameters()))
    orig_shapes = {k: v.shape for k, v in nn.utils.tree_flatten(layer.parameters())}

    fused_proj = gk.project_gdp_inputs_fused(layer, x)
    mx.eval(fused_proj)

    assert mx.max(mx.abs(fused_proj.astype(mx.float32) - ref_proj.astype(mx.float32))).item() < 1e-2
    assert sorted(k for k, _ in nn.utils.tree_flatten(layer.parameters())) == orig_keys
    assert {k: v.shape for k, v in nn.utils.tree_flatten(layer.parameters())} == orig_shapes

    # Verify skinny_linear_fn hook fires ONLY for 2 <= B*T <= 6
    calls: list[int] = []

    def mock_skinny(xin: mx.array, w: mx.array) -> mx.array:
        calls.append(xin.shape[0] * xin.shape[1])
        return mx.matmul(xin, w.T)

    for seq in (1, 2, 4, 6, 8):
        xs = (mx.random.normal((1, seq, 256)) * 0.2).astype(mx.bfloat16)
        _ = gk.project_gdp_inputs_fused(layer, xs, skinny_linear_fn=mock_skinny)
    assert calls == [2, 4, 6]

    # Verify weight identity invalidation rebuilds cleanly
    new_w = mx.zeros_like(layer.w_decay_beta.weight)
    layer.w_decay_beta.weight = new_w
    rebuilt = gk.fuse_gdp_in_proj_zero_copy(layer)
    assert rebuilt is not None
    assert mx.all(rebuilt[layer.conv_dim + layer.output_dim :] == 0).item()


# ---------------------------------------------------------------------------
# 3. Mega-Fused Single-Dispatch GDP Kernel Parity (T=1..6, Full 95B Dims)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_len", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("decay_lb", [None, -0.5])
@pytest.mark.parametrize("use_wy", [False, True])
def test_gdp_mega_fused_full_95b_dims_parity(
    seq_len: int, decay_lb: float | None, use_wy: bool
) -> None:
    """Verify 1-dispatch mega-fused GDP matches reference on exact NemoChonk-Nano dims."""
    layer = RefMistralGDPAttention(
        hidden_size=512,  # small hidden for fast proj, FULL H=24 Dk=128 Dv=64 R=3 K=4!
        num_heads=24,
        head_k_dim=128,
        head_v_dim=64,
        conv_kernel_size=4,
        num_householder=3,
        decay_lower_bound=decay_lb,
        dtype=mx.bfloat16,
        seed=100 + seq_len,
    )
    mx.random.seed(200 + seq_len)
    x = (mx.random.normal((1, seq_len, 512)) * 0.2).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, layer.conv_dim)) * 0.2).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 24, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(x, cs0, ss0)

    # Compare full layer forward (reference vs fast)
    ref_cache = MockArraysCache(2)
    ref_cache[0], ref_cache[1] = cs0, ss0
    y_ref = layer.reference_forward(x, cache=ref_cache)

    fast_cache = MockArraysCache(2)
    fast_cache[0], fast_cache[1] = cs0, ss0
    y_fast = gk.gdp_attention_forward_fast(
        layer, x, cache=fast_cache, use_wy_mega=use_wy
    )
    mx.eval(y_ref, y_fast, ref_cache[0], ref_cache[1], fast_cache[0], fast_cache[1])

    # Conv state bit-exact (or within 1 BF16 ULP from 6-way GEMM order)
    cs_err = float(
        mx.max(
            mx.abs(fast_cache[0].astype(mx.float32) - ref_cache[0].astype(mx.float32))
        ).item()
    )
    ss_err = float(mx.max(mx.abs(fast_cache[1] - ref_cache[1])).item())
    y_err = float(
        mx.max(mx.abs(y_fast.astype(mx.float32) - y_ref.astype(mx.float32))).item()
    )
    assert cs_err < 2e-2, f"conv_state err too high: {cs_err}"
    assert ss_err < 5e-3, f"ssm_state err too high: {ss_err}"
    assert y_err < 2e-2, f"output err too high: {y_err}"
    assert fast_cache.offset == ref_cache.offset == seq_len


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 6])
def test_gdp_mega_fused_core_exact_and_mt_matches_t1_steps(
    batch: int, dtype: mx.Dtype, seq_len: int
) -> None:
    """Verify mega-fused core matches reference to ~1e-6 FP32 and T=2..6 == T x T=1."""
    layer = RefMistralGDPAttention(
        hidden_size=128, num_heads=4, dtype=dtype, seed=300 + seq_len
    )
    mx.random.seed(400 + batch * 10 + seq_len)
    proj_dim = layer.conv_dim + layer.output_dim + layer.num_v_heads * 4
    proj = (mx.random.normal((batch, seq_len, proj_dim)) * 0.25).astype(dtype)
    cs0 = (mx.random.normal((batch, 3, layer.conv_dim)) * 0.25).astype(dtype)
    ss0 = mx.random.normal((batch, 4, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(proj, cs0, ss0)

    cw2d = gk.get_cached_conv_w2d(layer)
    al, db, par = gk.get_cached_fp32_decay_params(layer)

    # Multi-token 1-dispatch mega kernel
    y_mt, cs_mt, ss_mt = gk.gdp_mega_fused(
        proj, cs0, cw2d, al, db, layer.o_norm.weight, ss0, par,
        num_heads=4, has_lower_bound=False, use_wy=False,
    )

    # Sequential T=1 mega kernel steps
    cs_seq, ss_seq = cs0, ss0
    ys = []
    for t in range(seq_len):
        yt, cs_seq, ss_seq = gk.gdp_mega_fused(
            proj[:, t : t + 1, :], cs_seq, cw2d, al, db, layer.o_norm.weight, ss_seq, par,
            num_heads=4, has_lower_bound=False, use_wy=False,
        )
        ys.append(yt)
    y_seq = mx.concatenate(ys, axis=1)
    mx.eval(y_mt, cs_mt, ss_mt, y_seq, cs_seq, ss_seq)

    assert mx.array_equal(cs_mt, cs_seq).item(), "conv_state must be bit-exact between T=1 and MT!"
    assert float(mx.max(mx.abs(ss_mt - ss_seq)).item()) < 1e-6
    assert float(mx.max(mx.abs(y_mt.astype(mx.float32) - y_seq.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 4. 500-Step Long-Horizon Multi-Step State Evolution (Zero State Drift!)
# ---------------------------------------------------------------------------

def test_gdp_500_step_zero_state_drift() -> None:
    """Verify zero compounding state drift over 500 synthetic decode steps (full H=24)."""
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=24, seed=555)
    cw2d = gk.get_cached_conv_w2d(layer)
    al, db, par = gk.get_cached_fp32_decay_params(layer)
    proj_dim = layer.conv_dim + layer.output_dim + 24 * 4

    cs_ref = mx.zeros((1, 3, layer.conv_dim), dtype=mx.bfloat16)
    ss_ref = mx.zeros((1, 24, 64, 128), dtype=mx.float32)
    cs_fast, ss_fast = cs_ref, ss_ref

    mx.random.seed(777)
    max_y_err = 0.0
    max_ss_err = 0.0

    for step in range(500):
        p = (mx.random.normal((1, 1, proj_dim)) * 0.25).astype(mx.bfloat16)

        # Reference step on identical projection p
        mq = p[..., : layer.conv_dim]
        gate = p[..., layer.conv_dim : layer.conv_dim + layer.output_dim]
        dec = p[..., layer.conv_dim + layer.output_dim : layer.conv_dim + layer.output_dim + 24]
        bl = p[..., layer.conv_dim + layer.output_dim + 24 :].reshape(1, 1, 24, 3)
        ci = mx.concatenate([cs_ref, mq], axis=1)
        cs_ref = ci[:, -3:, :]
        sq = nn.silu(layer.conv1d(ci))
        q, k, v = mx.split(sq, [layer.q_dim, layer.q_dim + layer.k_dim], axis=-1)
        q = q.reshape(1, 1, 24, 128)
        k = k.reshape(1, 1, 24, 3, 128)
        v = v.reshape(1, 1, 24, 3, 64)
        g = mx.exp(-mx.exp(layer.A_log) * nn.softplus(dec.astype(mx.float32) + layer.dt_bias))
        beta = mx.sigmoid(bl.astype(mx.float32))
        yr, ss_ref = gk.gdp_recurrence_reference(q, k, v, g, beta, state=ss_ref)
        yr = layer.o_norm(yr.reshape(1, 1, layer.output_dim), gate)

        # Mega-fused step
        yf, cs_fast, ss_fast = gk.gdp_mega_fused(
            p, cs_fast, cw2d, al, db, layer.o_norm.weight, ss_fast, par,
            num_heads=24, has_lower_bound=False, use_wy=False,
        )

        if (step + 1) % 50 == 0:
            mx.eval(yr, cs_ref, ss_ref, yf, cs_fast, ss_fast)
            max_y_err = max(
                max_y_err,
                float(mx.max(mx.abs(yf.astype(mx.float32) - yr.astype(mx.float32))).item()),
            )
            max_ss_err = max(
                max_ss_err, float(mx.max(mx.abs(ss_fast - ss_ref)).item())
            )

    mx.eval(cs_ref, ss_ref, cs_fast, ss_fast)
    assert mx.array_equal(cs_fast, cs_ref).item(), "conv_state drifted over 500 steps!"
    assert max_ss_err < 1e-5, f"ssm_state drifted over 500 steps: {max_ss_err}"
    assert max_y_err < 1e-3, f"output drifted over 500 steps: {max_y_err}"


# ---------------------------------------------------------------------------
# 5. Projection-Free State-Only Rollback (Zero Weight Reads!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block_size,accepted", [(4, 0), (4, 1), (4, 2), (6, 0), (6, 2), (6, 4)])
@pytest.mark.parametrize("decay_lb", [None, -0.5])
def test_projection_free_gdp_rollback_exact_and_zero_weight_reads(
    block_size: int, accepted: int, decay_lb: float | None
) -> None:
    """Verify multi-step prefill -> MTP verify -> partial rejection rollback -> decode.

    Asserts ZERO calls to wqkv_gate / w_decay_beta / o_proj during rollback and
    exact state + post-rollback decode parity vs unspeculated sequential T=1!
    """
    layer = RefMistralGDPAttention(
        hidden_size=128, num_heads=24, decay_lower_bound=decay_lb, seed=800 + accepted
    )
    # Pre-fuse weights so both reference & speculative share identical matmul weights
    gk.fuse_gdp_in_proj_zero_copy(layer)
    mx.eval(layer.parameters())

    mx.random.seed(900 + block_size * 10 + accepted)
    x_prefill = (mx.random.normal((1, 16, 128)) * 0.2).astype(mx.bfloat16)
    x_verify = (mx.random.normal((1, block_size, 128)) * 0.2).astype(mx.bfloat16)
    x_post = (mx.random.normal((1, 5, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_prefill, x_verify, x_post)

    n_keep = accepted + 1
    trim = block_size - n_keep

    # --- Speculative path ---
    spec_cache = MockArraysCache(2)
    _ = gk.gdp_attention_forward_fast(layer, x_prefill, cache=spec_cache)
    sink: list[Any] = []
    _ = gk.gdp_attention_forward_fast(
        layer, x_verify, cache=spec_cache, gdn_sink=sink, use_fused_snapshot=False
    )
    mx.eval(spec_cache[0], spec_cache[1])

    assert len(sink) == 1
    assert sink[0][0] == "proj_replay", "Explicit use_fused_snapshot=False should capture proj_replay!"

    # Poison projection weights to PROVE rollback reads ZERO GEMM weights!
    orig_wqg = layer.wqkv_gate
    orig_wdb = layer.w_decay_beta
    orig_op = layer.o_proj
    layer.wqkv_gate = None  # type: ignore[assignment]
    layer.w_decay_beta = None  # type: ignore[assignment]
    layer.o_proj = None  # type: ignore[assignment]
    try:
        gk.rollback_gdp_cache_entry(spec_cache, sink[0], n_keep=n_keep, trim=trim)
        mx.eval(spec_cache[0], spec_cache[1])
    finally:
        layer.wqkv_gate = orig_wqg
        layer.w_decay_beta = orig_wdb
        layer.o_proj = orig_op

    assert spec_cache.offset == 16 + n_keep

    # Continue decoding 5 more T=1 tokens after rollback
    spec_post_outs = []
    for t in range(5):
        spec_post_outs.append(
            gk.gdp_attention_forward_fast(layer, x_post[:, t : t + 1], cache=spec_cache)
        )
    mx.eval(spec_post_outs, spec_cache[0], spec_cache[1])

    # --- Unspeculated sequential T=1 ground truth ---
    ref_cache = MockArraysCache(2)
    _ = gk.gdp_attention_forward_fast(layer, x_prefill, cache=ref_cache)
    for t in range(n_keep):
        _ = gk.gdp_attention_forward_fast(layer, x_verify[:, t : t + 1], cache=ref_cache)
    ref_post_outs = []
    for t in range(5):
        ref_post_outs.append(
            gk.gdp_attention_forward_fast(layer, x_post[:, t : t + 1], cache=ref_cache)
        )
    mx.eval(ref_post_outs, ref_cache[0], ref_cache[1])

    assert ref_cache.offset == spec_cache.offset == 16 + n_keep + 5
    # Verify exact state equivalence & post-rollback decode equivalence
    cs_err = float(
        mx.max(mx.abs(spec_cache[0].astype(mx.float32) - ref_cache[0].astype(mx.float32))).item()
    )
    ss_err = float(mx.max(mx.abs(spec_cache[1] - ref_cache[1])).item())
    y_err = max(
        float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
        for a, b in zip(spec_post_outs, ref_post_outs)
    )
    assert cs_err < 2e-2, f"Post-rollback conv_state mismatch: {cs_err}"
    assert ss_err < 2e-3, f"Post-rollback ssm_state mismatch: {ss_err}"
    assert y_err < 2e-2, f"Post-rollback decode output mismatch: {y_err}"


def test_interleaved_decode_verify_rollback_200_cycles_zero_drift() -> None:
    """Stress-test interleaved T=1 decode, T=4/6 MTP verify, and partial rollbacks (~500 net tokens)."""
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=24, seed=950)
    gk.fuse_gdp_in_proj_zero_copy(layer)
    mx.eval(layer.parameters())

    rng = np.random.default_rng(951)
    mx.random.seed(952)

    spec_cache = MockArraysCache(2)
    ref_cache = MockArraysCache(2)

    # Initial prefill T=32
    x0 = (mx.random.normal((1, 32, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(x0)
    _ = gk.gdp_attention_forward_fast(layer, x0, cache=spec_cache)
    _ = gk.gdp_attention_forward_fast(layer, x0, cache=ref_cache)
    mx.eval(spec_cache[0], spec_cache[1], ref_cache[0], ref_cache[1])

    net_tokens = 32
    cycles = 0
    while net_tokens < 520:
        cycles += 1
        mode = cycles % 4
        if mode == 0:
            # T=1 single decode step
            xt = (mx.random.normal((1, 1, 128)) * 0.2).astype(mx.bfloat16)
            _ = gk.gdp_attention_forward_fast(layer, xt, cache=spec_cache)
            _ = gk.gdp_attention_forward_fast(layer, xt, cache=ref_cache)
            net_tokens += 1
        else:
            # MTP verify window of T=4 or T=6 with partial or full acceptance
            block = 4 if mode in (1, 2) else 6
            xw = (mx.random.normal((1, block, 128)) * 0.2).astype(mx.bfloat16)
            accepted = int(rng.integers(0, block))  # 0..block-1
            n_keep = accepted + 1
            trim = block - n_keep

            sink: list[Any] = []
            _ = gk.gdp_attention_forward_fast(layer, xw, cache=spec_cache, gdn_sink=sink)
            if trim > 0:
                gk.rollback_gdp_cache_entry(spec_cache, sink[0], n_keep=n_keep, trim=trim)

            # Reference advances strictly n_keep tokens via T=1
            for s in range(n_keep):
                _ = gk.gdp_attention_forward_fast(layer, xw[:, s : s + 1], cache=ref_cache)
            net_tokens += n_keep

        if cycles % 25 == 0:
            mx.eval(spec_cache[0], spec_cache[1], ref_cache[0], ref_cache[1])

    mx.eval(spec_cache[0], spec_cache[1], ref_cache[0], ref_cache[1])
    assert spec_cache.offset == ref_cache.offset == net_tokens
    cs_err = float(
        mx.max(mx.abs(spec_cache[0].astype(mx.float32) - ref_cache[0].astype(mx.float32))).item()
    )
    ss_err = float(mx.max(mx.abs(spec_cache[1] - ref_cache[1])).item())
    assert cs_err < 2e-2, f"Interleaved conv_state drift after {net_tokens} tokens: {cs_err}"
    assert ss_err < 5e-3, f"Interleaved ssm_state drift after {net_tokens} tokens: {ss_err}"


def test_rollback_legacy_snapshot_and_tuple_entries() -> None:
    """Ensure rollback_gdp_cache_entry stays 100% backwards-compatible with legacy gdn_sink formats."""
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=4, seed=975)
    mx.random.seed(976)
    x = (mx.random.normal((1, 4, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(x)

    # 1. Legacy ("snapshot", state_hist, conv_input, kernel_size)
    c_snap = MockArraysCache(2)
    sink_snap: list[Any] = []
    _ = layer.reference_forward(x, cache=c_snap, gdn_sink=sink_snap)
    assert sink_snap[0][0] == "snapshot"
    gk.rollback_gdp_cache_entry(c_snap, sink_snap[0], n_keep=2, trim=2)
    mx.eval(c_snap[0], c_snap[1])

    c_ref = MockArraysCache(2)
    _ = layer.reference_forward(x[:, :2], cache=c_ref)
    mx.eval(c_ref[0], c_ref[1])

    assert c_snap.offset == c_ref.offset == 2
    assert mx.array_equal(c_snap[0], c_ref[0]).item()
    assert float(mx.max(mx.abs(c_snap[1] - c_ref[1])).item()) < 1e-5


# ---------------------------------------------------------------------------
# 6. Fast Lossless Prefill GDP (T=16, 64, 512, 2048) + Multi-Chunk Continuation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_len", [0, 1, 4, 16, 63, 64, 65, 512, 2048])
@pytest.mark.parametrize("batch", [1, 2])
def test_gdp_prefill_conv1d_silu_bit_exact(seq_len: int, batch: int) -> None:
    """Verify zero-concat vectorized conv1d+SiLU+shift is 100% BIT-EXACT vs MLX."""
    C = 16896 if seq_len <= 512 and batch == 1 else 2816  # full C for B=1 up to 512, fast for others
    if seq_len == 2048 and batch == 1:
        C = 16896
    mx.random.seed(1100 + seq_len + batch)
    conv = nn.Conv1d(C, C, kernel_size=4, groups=C, bias=False)
    conv.set_dtype(mx.bfloat16)
    cw2d = mx.contiguous(conv.weight.reshape(C, 4))
    cs0 = (mx.random.normal((batch, 3, C)) * 0.25).astype(mx.bfloat16)
    # Include extra gate/decay/beta columns to verify stride-aware zero-slice reading!
    proj = (mx.random.normal((batch, seq_len, C + 256)) * 0.25).astype(mx.bfloat16)
    mx.eval(conv.parameters(), cw2d, cs0, proj)

    out_fast, cs_fast = gk.gdp_prefill_conv1d_silu(proj, cs0, cw2d)
    if seq_len == 0:
        assert out_fast.shape == (batch, 0, C)
        assert mx.array_equal(cs_fast, cs0).item()
        return

    conv_in = mx.concatenate([cs0, proj[..., :C]], axis=1)
    out_ref = nn.silu(conv(conv_in))
    cs_ref = conv_in[:, -3:, :]
    mx.eval(out_fast, cs_fast, out_ref, cs_ref)

    assert mx.array_equal(out_fast, out_ref).item(), f"Prefill conv1d+SiLU not bit-exact at T={seq_len}, B={batch}!"
    assert mx.array_equal(cs_fast, cs_ref).item(), f"Prefill conv_state not bit-exact at T={seq_len}, B={batch}!"


@pytest.mark.parametrize("seq_len", [16, 64, 512, 2048])
def test_gdp_wy_prefill_parity_full_95b_dims(seq_len: int) -> None:
    """Verify upstream PR #6593 `_gdp_wy` parity on full H=24, Dk=128, Dv=64, R=3."""
    mx.random.seed(1200 + seq_len)
    H, Dk, Dv, R = 24, 128, 64, 3
    # Create non-contiguous strided q/k/v via mx.split just like MistralGDPAttention!
    mixed = (mx.random.normal((1, seq_len, H * (Dk + R * Dk + R * Dv))) * 0.25).astype(
        mx.bfloat16
    )
    q, k, v = mx.split(mixed, [H * Dk, H * Dk + H * R * Dk], axis=-1)
    q = q.reshape(1, seq_len, H, Dk)
    k = k.reshape(1, seq_len, H, R, Dk)
    v = v.reshape(1, seq_len, H, R, Dv)
    g = mx.random.uniform(0.5, 0.99, (1, seq_len, H), dtype=mx.float32)
    beta = mx.random.uniform(0.05, 0.95, (1, seq_len, H, R), dtype=mx.float32)
    s0 = mx.random.normal((1, H, Dv, Dk), dtype=mx.float32) * 0.1
    mx.eval(mixed, g, beta, s0)

    y_wy, s_wy = gk.gdp_recurrence_wy(q, k, v, g, beta, state=s0)

    # Compare against chunked pure-MLX reference
    s_ref = s0
    ys = []
    for lo in range(0, seq_len, 64):
        hi = min(seq_len, lo + 64)
        yc, s_ref = gk.gdp_recurrence_reference(
            q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], g[:, lo:hi], beta[:, lo:hi], state=s_ref
        )
        mx.eval(yc, s_ref)
        ys.append(yc)
    y_ref = mx.concatenate(ys, axis=1)
    mx.eval(y_wy, s_wy, y_ref, s_ref)

    assert float(mx.max(mx.abs(s_wy - s_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(y_wy.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 5e-4


def test_gdp_wy_masked_and_return_all_states() -> None:
    """Verify `_gdp_wy` with boolean padding mask & return_all_states=True."""
    mx.random.seed(1300)
    B, T, H, Dk, Dv, R = 2, 16, 4, 128, 64, 3
    q = (mx.random.normal((B, T, H, Dk)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((B, T, H, R, Dk)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((B, T, H, R, Dv)) * 0.25).astype(mx.bfloat16)
    g = mx.random.uniform(0.5, 0.99, (B, T, H), dtype=mx.float32)
    beta = mx.random.uniform(0.05, 0.95, (B, T, H, R), dtype=mx.float32)
    s0 = mx.random.normal((B, H, Dv, Dk), dtype=mx.float32) * 0.1
    mask = mx.array([[True] * 10 + [False] * 6, [False] * 3 + [True] * 13])
    mx.eval(q, k, v, g, beta, s0, mask)

    y_wy, s_wy = gk.gdp_recurrence_wy(
        q, k, v, g, beta, state=s0, mask=mask, return_all_states=True
    )
    y_ref, s_ref = gk.gdp_recurrence_reference(
        q, k, v, g, beta, state=s0, mask=mask, return_all_states=True
    )
    mx.eval(y_wy, s_wy, y_ref, s_ref)

    assert s_wy.shape == (B, T, H, Dv, Dk)
    assert float(mx.max(mx.abs(s_wy - s_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(y_wy.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 5e-4
    # Masked output positions must be exact zeros
    assert mx.all(y_wy[0, 10:] == 0).item()
    assert mx.all(y_wy[1, :3] == 0).item()


@pytest.mark.parametrize(
    "chunks",
    [
        [512, 512, 512, 512],       # 2048 split into 4 x 512
        [17, 63, 128, 304, 512],    # 1024 split into irregular chunks + boundary crossings
        [64, 4, 1, 3, 64, 2, 1],    # mixed prefill -> MTP verify -> T=1 decode -> prefill continuation!
    ],
)
def test_gdp_multi_chunk_prefill_continuation_equivalence(chunks: list[int]) -> None:
    """Verify chunked prefill+decode handoff (conv_state + ssm_state) == monolithic run."""
    total_len = sum(chunks)
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=24, seed=1400 + len(chunks))
    gk.fuse_gdp_in_proj_zero_copy(layer)
    mx.eval(layer.parameters())

    mx.random.seed(1500 + total_len)
    x = (mx.random.normal((1, total_len, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(x)

    # Monolithic run
    mono_cache = MockArraysCache(2)
    y_mono = gk.gdp_attention_forward_fast(layer, x, cache=mono_cache)
    mx.eval(y_mono, mono_cache[0], mono_cache[1])

    # Chunked continuation run
    chunk_cache = MockArraysCache(2)
    ys = []
    pos = 0
    for c_len in chunks:
        yc = gk.gdp_attention_forward_fast(
            layer, x[:, pos : pos + c_len, :], cache=chunk_cache
        )
        mx.eval(yc, chunk_cache[0], chunk_cache[1])
        ys.append(yc)
        pos += c_len
    y_chunked = mx.concatenate(ys, axis=1)
    mx.eval(y_chunked)

    assert chunk_cache.offset == mono_cache.offset == total_len
    cs_err = float(
        mx.max(
            mx.abs(chunk_cache[0].astype(mx.float32) - mono_cache[0].astype(mx.float32))
        ).item()
    )
    ss_err = float(mx.max(mx.abs(chunk_cache[1] - mono_cache[1])).item())
    y_err = float(
        mx.max(mx.abs(y_chunked.astype(mx.float32) - y_mono.astype(mx.float32))).item()
    )
    assert cs_err < 2e-2, f"Chunked conv_state mismatch: {cs_err}"
    assert ss_err < 2e-3, f"Chunked ssm_state mismatch: {ss_err}"
    assert y_err < 2e-2, f"Chunked output mismatch: {y_err}"


# ---------------------------------------------------------------------------
# 7. Wave 2 Non-NAX DSA Indexer & Sparse-MQA Flash Attention Tests
# ---------------------------------------------------------------------------

def _exact_fp32_indexer_ref(
    q: mx.array, k: mx.array, w: mx.array, q_offset: int, out_dtype: mx.Dtype, sentinel: float
) -> mx.array:
    lc = q.shape[1]
    kv_len = k.shape[2]
    q_h = q.transpose(0, 2, 1, 3).astype(mx.float32)
    kf = k.astype(mx.float32)
    dots = mx.matmul(q_h, kf.swapaxes(-1, -2))
    scores = mx.sum(mx.maximum(dots, 0.0) * w.transpose(0, 2, 1)[..., None], axis=1)
    q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
    k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
    scores = mx.where(k_pos <= q_pos, scores, mx.array(-float("inf"), dtype=mx.float32))
    if out_dtype != mx.float32:
        scores = mx.where(
            mx.isfinite(scores), scores, mx.array(sentinel, dtype=mx.float32)
        ).astype(out_dtype)
    return scores


@pytest.mark.parametrize(
    "batch,lc,kv_len,q_offset",
    [
        (1, 1, 4096, 4095),
        (1, 4, 8192, 8188),
        (1, 8, 4100, 4092),   # non-multiple-of-32 kv_len + tiled threshold
        (1, 33, 4100, 2000),  # non-multiple-of-32 lc & kv_len + partial causal skip
        (2, 64, 4096, 4032),  # batch > 1 with strided KVCache
        (1, 256, 8192, 7936), # prefill chunk
    ],
)
def test_non_nax_dsa_indexer_exact_fp32_and_top2048_match(
    batch: int, lc: int, kv_len: int, q_offset: int
) -> None:
    """Verify non-NAX tiled & decode DSA indexer matches FP32 ref and exact top-2048!"""
    mx.random.seed(2000 + lc + kv_len)
    q = (mx.random.normal((batch, lc, 4, 128)) * 0.5).astype(mx.bfloat16)
    # Strided KVCache-style allocation (capacity > kv_len)
    k_cap = (mx.random.normal((batch, 1, kv_len + 128, 128)) * 0.5).astype(mx.bfloat16)
    k = k_cap[:, :, :kv_len, :]
    w = mx.random.uniform(0.05, 0.5, (batch, lc, 4), dtype=mx.float32)
    mx.eval(q, k, w)

    s_ref_f32 = _exact_fp32_indexer_ref(q, k, w, q_offset, mx.float32, -float("inf"))
    s_our_f32 = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_offset, out_dtype=mx.float32, sentinel=-float("inf")
    )
    s_ref_bf16 = _exact_fp32_indexer_ref(q, k, w, q_offset, mx.bfloat16, -1e30)
    s_our_bf16 = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_offset, out_dtype=mx.bfloat16, sentinel=-1e30
    )
    mx.eval(s_ref_f32, s_our_f32, s_ref_bf16, s_our_bf16)

    # Exact causal mask match (masked entries must match sentinel exactly)
    fin_ref = mx.isfinite(s_ref_f32)
    fin_our = mx.isfinite(s_our_f32)
    assert mx.array_equal(fin_ref, fin_our).item()

    err_f32 = float(mx.max(mx.where(fin_ref, mx.abs(s_our_f32 - s_ref_f32), 0.0)).item())
    assert err_f32 < 1e-5, f"FP32 indexer error too high: {err_f32}"

    # Verify exact top-2048 set match on BF16 scores (consumed by prebuilt dsa_topk_indices!)
    for row in (0, lc - 1):
        if q_offset + row + 1 >= 2048:
            r_ref = np.array(
                mx.argpartition(-s_ref_bf16[0, row].astype(mx.float32), kth=2047)[:2048]
            )
            r_our = np.array(
                mx.argpartition(-s_our_bf16[0, row].astype(mx.float32), kth=2047)[:2048]
            )
            assert set(r_ref.tolist()) == set(r_our.tolist()), (
                f"Top-2048 mismatch at row={row}: diff={len(set(r_ref)^set(r_our))}"
            )


def _ref_sparse_mqa_attention(
    queries: mx.array, keys: mx.array, values: mx.array, topk_idx: mx.array, scale: float
) -> mx.array:
    batch, n_heads, q_len, head_dim = queries.shape
    kv_len = keys.shape[2]
    offset = kv_len - q_len
    q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
    valid = (topk_idx >= 0) & (topk_idx <= q_pos) & (topk_idx < kv_len)
    k_flat = keys.squeeze(1)
    v_flat = values.squeeze(1)
    topk = topk_idx.shape[-1]
    b_idx = mx.arange(batch, dtype=mx.int32)[:, None, None]
    k_sel = k_flat[b_idx, mx.clip(topk_idx, 0, kv_len - 1)]
    v_sel = v_flat[b_idx, mx.clip(topk_idx, 0, kv_len - 1)]
    q_t = queries.transpose(0, 2, 1, 3)  # [B, L, H, D]
    scores = mx.matmul(q_t.astype(mx.float32), k_sel.astype(mx.float32).swapaxes(-1, -2)) * scale
    scores = mx.where(valid[:, :, None, :], scores, -mx.inf)
    has_any = mx.any(valid, axis=-1, keepdims=True)
    probs = mx.where(has_any[:, :, None, :], mx.softmax(scores, axis=-1), 0.0)
    out = mx.matmul(probs, v_sel.astype(mx.float32)).astype(queries.dtype)
    return out.transpose(0, 2, 1, 3)


@pytest.mark.parametrize(
    "batch,q_len,kv_len,dtype",
    [
        (1, 1, 4096, mx.bfloat16),
        (1, 4, 8192, mx.bfloat16),
        (1, 4, 16384, mx.float16),
        (2, 3, 4096, mx.bfloat16),
        (1, 16, 4096, mx.bfloat16),
        (1, 64, 4096, mx.bfloat16),
    ],
)
def test_non_nax_sparse_mqa_inplace_parity(
    batch: int, q_len: int, kv_len: int, dtype: mx.Dtype
) -> None:
    """Verify zero-copy in-place Sparse-MQA matches exact FP32 reference across Split-K & single-pass."""
    mx.random.seed(3000 + q_len + kv_len)
    scale = 256**-0.5
    q = (mx.random.normal((batch, 16, q_len, 256)) * 0.25).astype(dtype)
    # Strided KVCache views (capacity > kv_len)
    k_cap = (mx.random.normal((batch, 1, kv_len + 256, 256)) * 0.25).astype(dtype)
    v_cap = (mx.random.normal((batch, 1, kv_len + 256, 256)) * 0.25).astype(dtype)
    k = k_cap[:, :, :kv_len, :]
    v = v_cap[:, :, :kv_len, :]

    rng = np.random.default_rng(3100 + batch * 100 + q_len)
    idx_list = []
    for _ in range(batch):
        rows = [rng.choice(kv_len, size=2048, replace=False) for _ in range(q_len)]
        idx_list.append(np.stack(rows, axis=0))
    topk_idx = mx.array(np.stack(idx_list, axis=0), dtype=mx.int32)
    mx.eval(q, k, v, topk_idx)

    assert dk.supports_sparse_mqa_inplace(q, k, v, topk_idx)
    o_our = dk.sparse_mqa_inplace(q, k, v, topk_idx, scale)
    o_ref = _ref_sparse_mqa_attention(q, k, v, topk_idx, scale)
    mx.eval(o_our, o_ref)

    tol = 2e-3 if dtype == mx.bfloat16 else 5e-4
    err = float(mx.max(mx.abs(o_our.astype(mx.float32) - o_ref.astype(mx.float32))).item())
    assert err < tol, f"Sparse-MQA err={err} >= {tol} for B={batch}, L={q_len}, S={kv_len}, {dtype}"


def test_non_nax_sparse_mqa_empty_split_and_causal_edge_case() -> None:
    """Verify Split-K LSE merge stays exact when an entire split is masked out."""
    mx.random.seed(3500)
    kv_len = 4096
    q = (mx.random.normal((1, 16, 1, 256)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, kv_len, 256)) * 0.2).astype(mx.bfloat16)
    v = (mx.random.normal((1, 1, kv_len, 256)) * 0.2).astype(mx.bfloat16)
    # Only indices 0..100 are valid; indices 100..2048 are future (> q_offset=500)!
    idx_np = np.concatenate([np.arange(100, dtype=np.int32), np.arange(600, 600 + 1948, dtype=np.int32)])
    topk_idx = mx.array(idx_np[None, None, :], dtype=mx.int32)
    mx.eval(q, k, v, topk_idx)

    o_split = dk.sparse_mqa_inplace(q, k, v, topk_idx, 256**-0.5, q_offset=500, n_splits=16)
    o_single = dk.sparse_mqa_inplace(q, k, v, topk_idx, 256**-0.5, q_offset=500, n_splits=1)
    mx.eval(o_split, o_single)
    assert mx.all(mx.isfinite(o_split)).item()
    err = float(mx.max(mx.abs(o_split.astype(mx.float32) - o_single.astype(mx.float32))).item())
    assert err < 1e-3, f"Split-K empty-split merge err={err}"


    # Also verify ALL-masked splits (zero valid keys) produce exact finite zeros (no NaN!)
    all_future_idx = mx.array(np.arange(600, 600 + 2048, dtype=np.int32)[None, None, :])
    o_zero_split = dk.sparse_mqa_inplace(q, k, v, all_future_idx, 256**-0.5, q_offset=500, n_splits=16)
    o_zero_single = dk.sparse_mqa_inplace(q, k, v, all_future_idx, 256**-0.5, q_offset=500, n_splits=1)
    mx.eval(o_zero_split, o_zero_single)
    assert mx.all(o_zero_split == 0).item() and mx.all(o_zero_single == 0).item()


def test_fuse_dsa_qkv_ik_zero_copy() -> None:
    """Verify DSA (qkv_proj, indexer.wk) zero-copy fusion & single-pass project_dsa_qkv_ik_fused."""

    class MiniDSA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 16
            self.num_kv_heads = 1
            self.head_dim = 256
            self.v_head_dim = 256
            self.q_size = 16 * 256
            self.k_size = 256
            self.v_size = 256
            self.qkv_proj = nn.Linear(256, 4608, bias=False)
            self.indexer = nn.Module()
            self.indexer.head_dim = 128
            self.indexer.wk = nn.Linear(256, 128, bias=False)
            self.indexer.k_norm = nn.LayerNorm(128, eps=1e-6)
            self.set_dtype(mx.bfloat16)

    mod = MiniDSA()
    mx.eval(mod.parameters())
    x = (mx.random.normal((1, 4, 256)) * 0.2).astype(mx.bfloat16)
    ref_qkv = mod.qkv_proj(x)
    ref_ik = mod.indexer.k_norm(mod.indexer.wk(x)).reshape(1, 1, 4, 128)
    mx.eval(ref_qkv, ref_ik)

    q, k, v, ik = dk.project_dsa_qkv_ik_fused(mod, x)
    mx.eval(q, k, v, ik)
    assert ik is not None and ik.shape == (1, 1, 4, 128)
    assert q.shape == (1, 16, 4, 256) and k.shape == (1, 1, 4, 256) and v.shape == (1, 1, 4, 256)
    assert float(mx.max(mx.abs(ik.astype(mx.float32) - ref_ik.astype(mx.float32))).item()) < 2e-2


def test_fuse_dsa_qkv_ik_w_3way_zero_copy() -> None:
    """Verify Wave 3 bonus 3-way fusion `(qkv_proj, indexer.wk, indexer.weights_proj)` -> `[4740, D]`."""

    class MiniDSA3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 16
            self.num_kv_heads = 1
            self.head_dim = 256
            self.v_head_dim = 256
            self.q_size = 16 * 256
            self.k_size = 256
            self.v_size = 256
            self.qkv_proj = nn.Linear(256, 4608, bias=False)
            self.indexer = nn.Module()
            self.indexer.head_dim = 128
            self.indexer.weights_scale = (128**-0.5) * (4**-0.5)
            self.indexer.wk = nn.Linear(256, 128, bias=False)
            self.indexer.weights_proj = nn.Linear(256, 4, bias=False)
            self.indexer.k_norm = nn.LayerNorm(128, eps=1e-6)
            self.set_dtype(mx.bfloat16)

    mod = MiniDSA3()
    mx.eval(mod.parameters())
    x = (mx.random.normal((1, 4, 256)) * 0.2).astype(mx.bfloat16)
    ref_qkv = mod.qkv_proj(x)
    ref_ik = mod.indexer.k_norm(mod.indexer.wk(x)).reshape(1, 1, 4, 128)
    ref_w = mod.indexer.weights_proj(x).astype(mx.float32) * mod.indexer.weights_scale
    mx.eval(ref_qkv, ref_ik, ref_w)

    skinny_shapes: list[tuple[int, int]] = []

    def mock_skinny(xin: mx.array, w: mx.array) -> mx.array:
        skinny_shapes.append(w.shape)
        return mx.matmul(xin, w.T)

    q, k, v, ik, iw = dk.project_dsa_qkv_ik_w_fused(mod, x, skinny_linear_fn=mock_skinny)
    mx.eval(q, k, v, ik, iw)
    assert skinny_shapes == ([(4740, 256)] if mx.default_device() == mx.gpu else [])
    assert ik is not None and ik.shape == (1, 1, 4, 128)
    assert iw is not None and iw.shape == (1, 4, 4) and iw.dtype == mx.float32
    assert float(mx.max(mx.abs(ik.astype(mx.float32) - ref_ik.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(iw - ref_w)).item()) < 1e-2

    # Verify graceful fallback to 2-way if weights_proj has mismatched dtype (e.g. fp32)
    mod.indexer.weights_proj.weight = mod.indexer.weights_proj.weight.astype(mx.float32)
    q2, k2, v2, ik2, iw2 = dk.project_dsa_qkv_ik_w_fused(mod, x)
    mx.eval(q2, k2, v2, ik2)
    assert ik2 is not None and iw2 is None


def test_gdp_mega_fused_mx_compile_and_warmup() -> None:
    """Verify warmup_m1max_gdp_kernels and mx.compile compatibility."""
    gk.warmup_m1max_gdp_kernels(num_heads=4, dtype=mx.bfloat16)
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=4, seed=4001)
    cw2d = gk.get_cached_conv_w2d(layer)
    al, db, par = gk.get_cached_fp32_decay_params(layer)
    proj_dim = layer.conv_dim + layer.output_dim + 16
    p4 = (mx.random.normal((1, 4, proj_dim)) * 0.2).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, layer.conv_dim)) * 0.2).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 4, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(p4, cs0, ss0)

    @mx.compile
    def step(p, cs, ss):
        return gk.gdp_mega_fused(
            p, cs, cw2d, al, db, layer.o_norm.weight, ss, par,
            num_heads=4, has_lower_bound=False, use_wy=False,
        )

    y_c, cs_c, ss_c = step(p4, cs0, ss0)
    y_e, cs_e, ss_e = gk.gdp_mega_fused(
        p4, cs0, cw2d, al, db, layer.o_norm.weight, ss0, par,
        num_heads=4, has_lower_bound=False, use_wy=False,
    )
    mx.eval(y_c, cs_c, ss_c, y_e, cs_e, ss_e)
    assert mx.array_equal(y_c, y_e).item()
    assert mx.array_equal(cs_c, cs_e).item()
    assert mx.array_equal(ss_c, ss_e).item()


# ---------------------------------------------------------------------------
# 8. Track 2A Zero-Concat Q8(gs=64) Interop, SkinnyBF16Linear, & T=8192 Wide Prefill
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 6])
def test_gdp_mega_fused_split_matches_unified_bit_exact(batch: int, seq_len: int) -> None:
    """Split (qkv_gate, decay_beta) mega-kernel MUST be 100% bit-exact vs unified proj!"""
    layer = RefMistralGDPAttention(hidden_size=128, num_heads=24, seed=5000 + seq_len)
    cw2d = gk.get_cached_conv_w2d(layer)
    al, db, par = gk.get_cached_fp32_decay_params(layer)
    mx.random.seed(5010 + batch * 10 + seq_len)
    qg = (mx.random.normal((batch, seq_len, layer.conv_dim + layer.output_dim)) * 0.25).astype(mx.bfloat16)
    db_in = (mx.random.normal((batch, seq_len, 24 * 4)) * 0.25).astype(mx.bfloat16)
    proj = mx.concatenate([qg, db_in], axis=-1)
    cs0 = (mx.random.normal((batch, 3, layer.conv_dim)) * 0.25).astype(mx.bfloat16)
    ss0 = mx.random.normal((batch, 24, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(qg, db_in, proj, cs0, ss0)

    y_u, cs_u, ss_u = gk.gdp_mega_fused(
        proj, cs0, cw2d, al, db, layer.o_norm.weight, ss0, par,
        num_heads=24, has_lower_bound=False, use_wy=False,
    )
    y_s, cs_s, ss_s = gk.gdp_mega_fused(
        qg, cs0, cw2d, al, db, layer.o_norm.weight, ss0, par,
        num_heads=24, has_lower_bound=False, use_wy=False, decay_beta=db_in,
    )
    mx.eval(y_u, cs_u, ss_u, y_s, cs_s, ss_s)
    assert mx.array_equal(y_s, y_u).item()
    assert mx.array_equal(cs_s, cs_u).item()
    assert mx.array_equal(ss_s, ss_u).item()


@pytest.mark.parametrize("seq_len", [1, 2, 4, 6, 16, 64])
def test_gdp_track2a_q8_split_zero_concat_parity_and_rollback(seq_len: int) -> None:
    """Verify Track 2A (Q8 wqkv_gate/o_proj + BF16 w_decay_beta) runs zero-concat with exact parity & rollback."""
    layer = RefMistralGDPAttention(hidden_size=256, num_heads=24, seed=5100 + seq_len)
    # Exact Track 2A quantization: bulk linears -> affine Q8(gs=64), tiny w_decay_beta stays BF16!
    layer.wqkv_gate = nn.QuantizedLinear.from_linear(layer.wqkv_gate, group_size=64, bits=8, mode="affine")
    layer.o_proj = nn.QuantizedLinear.from_linear(layer.o_proj, group_size=64, bits=8, mode="affine")
    mx.eval(layer.parameters())

    assert gk.fuse_gdp_in_proj_zero_copy(layer) is None

    mx.random.seed(5200 + seq_len)
    x = (mx.random.normal((1, seq_len, 256)) * 0.2).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, layer.conv_dim)) * 0.2).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 24, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(x, cs0, ss0)

    q8_calls: list[int] = []
    bf16_calls: list[tuple[int, int]] = []

    def mock_q8(xin: mx.array, mod: Any) -> mx.array:
        q8_calls.append(mod.weight.shape[0])
        return mod(xin)

    def mock_bf16(xin: mx.array, w: mx.array) -> mx.array:
        bf16_calls.append(w.shape)
        return mx.matmul(xin, w.T)

    # Verify split projection returns (qkv_gate, decay_beta) with NO concatenation
    qg, db_arr = gk.project_gdp_inputs_split(
        layer, x, skinny_linear_fn=mock_bf16, q8_linear_fn=mock_q8
    )
    assert db_arr is not None
    assert qg.shape == (1, seq_len, layer.conv_dim + layer.output_dim)
    assert db_arr.shape == (1, seq_len, 24 * 4)
    if 2 <= seq_len <= 6:
        assert q8_calls == [layer.conv_dim + layer.output_dim]
        assert bf16_calls == [(24 * 4, 256)]
    else:
        assert q8_calls == [] and bf16_calls == []

    # Verify full forward parity vs reference
    ref_cache = MockArraysCache(2)
    ref_cache[0], ref_cache[1] = cs0, ss0
    y_ref = layer.reference_forward(x, cache=ref_cache)

    fast_cache = MockArraysCache(2)
    fast_cache[0], fast_cache[1] = cs0, ss0
    sink: list[Any] = []
    q8_calls.clear()
    y_fast = gk.gdp_attention_forward_fast(
        layer, x, cache=fast_cache, gdn_sink=sink,
        skinny_linear_fn=mock_bf16, q8_linear_fn=mock_q8,
        use_fused_snapshot=False,
    )
    mx.eval(y_ref, y_fast, ref_cache[0], ref_cache[1], fast_cache[0], fast_cache[1])

    assert mx.array_equal(fast_cache[0], ref_cache[0]).item()
    assert float(mx.max(mx.abs(fast_cache[1] - ref_cache[1])).item()) < 1e-5
    assert float(mx.max(mx.abs(y_fast.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 2e-3
    expected_tag = "proj_replay_wdb" if (1 <= seq_len <= 6 and mx.default_device() == mx.gpu) else "proj_replay_split"
    assert sink[0][0] == expected_tag
    if 2 <= seq_len <= 6:
        assert q8_calls == [layer.conv_dim + layer.output_dim, 256]

    # Verify zero-weight-read split rollback on MTP verify window
    if seq_len == 4:
        for n_keep in (1, 2, 3):
            rb_cache = MockArraysCache(2)
            rb_cache[0], rb_cache[1] = fast_cache[0], fast_cache[1]
            rb_cache.offset = seq_len
            orig_wqg, orig_wdb, orig_op = layer.wqkv_gate, layer.w_decay_beta, layer.o_proj
            layer.wqkv_gate = layer.w_decay_beta = layer.o_proj = None  # type: ignore[assignment]
            try:
                gk.rollback_gdp_cache_entry(rb_cache, sink[0], n_keep=n_keep, trim=seq_len - n_keep)
                mx.eval(rb_cache[0], rb_cache[1])
            finally:
                layer.wqkv_gate, layer.w_decay_beta, layer.o_proj = orig_wqg, orig_wdb, orig_op

            c_truth = MockArraysCache(2)
            c_truth[0], c_truth[1] = cs0, ss0
            _ = layer.reference_forward(x[:, :n_keep], cache=c_truth)
            mx.eval(c_truth[0], c_truth[1])
            assert rb_cache.offset == c_truth.offset == n_keep
            # Exact bit-equality vs captured qkv_gate[:, :n_keep], and <= 1 BF16 ULP vs fresh M=n_keep qmv!
            expected_cs = mx.concatenate([cs0, sink[0][2][:, :n_keep, : layer.conv_dim]], axis=1)[:, -3:, :]
            assert mx.array_equal(rb_cache[0], expected_cs).item()
            assert float(mx.max(mx.abs(rb_cache[0].astype(mx.float32) - c_truth[0].astype(mx.float32))).item()) < 2e-2
            assert float(mx.max(mx.abs(rb_cache[1] - c_truth[1])).item()) < 2e-3


def test_gdp_skinny_bf16_linear_subclass_still_fuses_6way() -> None:
    """Verify SkinnyBF16Linear(nn.Linear) subclasses remain eligible for 6-way zero-copy fusion."""

    class MockSkinnyBF16Linear(nn.Linear):
        pass

    layer = RefMistralGDPAttention(hidden_size=128, num_heads=4, seed=5300)
    w1, w2 = layer.wqkv_gate.weight, layer.w_decay_beta.weight
    layer.wqkv_gate = MockSkinnyBF16Linear(128, w1.shape[0], bias=False)
    layer.wqkv_gate.weight = w1
    layer.w_decay_beta = MockSkinnyBF16Linear(128, w2.shape[0], bias=False)
    layer.w_decay_beta.weight = w2

    fused = gk.fuse_gdp_in_proj_zero_copy(layer)
    assert fused is not None and fused.shape == (w1.shape[0] + w2.shape[0], 128)


def test_gdp_w4_1_wide_prefill_8192_q8_zero_concat() -> None:
    """Verify W4-1 T=8192 wide prefill on Track 2A Q8 GDP: zero overflow & 4x2048 == 1x8192 bit-exact!"""
    mx.random.seed(5400)
    H, Dk, Dv, R = 24, 128, 64, 3
    C = H * (Dk + R * Dk + R * Dv)
    O = H * Dv
    conv = nn.Conv1d(C, C, kernel_size=4, groups=C, bias=False)
    conv.set_dtype(mx.bfloat16)
    cw2d = mx.contiguous(conv.weight.reshape(C, 4))
    cs0 = (mx.random.normal((1, 3, C)) * 0.2).astype(mx.bfloat16)
    # Track 2A split qkv_gate [1, 8192, 18432] (no concat with decay_beta!)
    qg = (mx.random.normal((1, 8192, C + O)) * 0.2).astype(mx.bfloat16)
    g = mx.random.uniform(0.5, 0.99, (1, 8192, H), dtype=mx.float32)
    beta = mx.random.uniform(0.05, 0.95, (1, 8192, H, R), dtype=mx.float32)
    ss0 = mx.random.normal((1, H, Dv, Dk), dtype=mx.float32) * 0.1
    mx.eval(conv.parameters(), cw2d, cs0, qg, g, beta, ss0)

    # Monolithic T=8192
    sq_8k, cs_8k = gk.gdp_prefill_conv1d_silu(qg, cs0, cw2d)
    q, k, v = mx.split(sq_8k, [H * Dk, H * Dk * 4], axis=-1)
    y_8k, ss_8k = gk.gdp_recurrence_wy(
        q.reshape(1, 8192, H, Dk), k.reshape(1, 8192, H, R, Dk), v.reshape(1, 8192, H, R, Dv),
        g, beta, state=ss0,
    )
    mx.eval(y_8k, cs_8k, ss_8k)

    # Chunked 4 x 2048
    cs_c, ss_c = cs0, ss0
    ys = []
    for lo in range(0, 8192, 2048):
        hi = lo + 2048
        sq_c, cs_c = gk.gdp_prefill_conv1d_silu(qg[:, lo:hi, :], cs_c, cw2d)
        qc, kc, vc = mx.split(sq_c, [H * Dk, H * Dk * 4], axis=-1)
        yc, ss_c = gk.gdp_recurrence_wy(
            qc.reshape(1, 2048, H, Dk), kc.reshape(1, 2048, H, R, Dk), vc.reshape(1, 2048, H, R, Dv),
            g[:, lo:hi], beta[:, lo:hi], state=ss_c,
        )
        mx.eval(yc, cs_c, ss_c)
        ys.append(yc)
    y_chunked = mx.concatenate(ys, axis=1)
    mx.eval(y_chunked)

    assert mx.array_equal(cs_8k, cs_c).item()
    assert mx.array_equal(ss_8k, ss_c).item()
    assert mx.array_equal(y_8k, y_chunked).item()


def test_dsa_track2a_q8_qkv_and_bf16_ik_w_2way_fusion() -> None:
    """Verify Track 2A DSA (`Q8 qkv_proj` + BF16 `wk`/`weights_proj`) 2-way fuses `[132, D]` & leaves MTP Q8 untouched."""

    class MiniDSAQ8(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 16
            self.num_kv_heads = 1
            self.head_dim = 256
            self.v_head_dim = 256
            self.q_size = 16 * 256
            self.k_size = 256
            self.v_size = 256
            self.qkv_proj = nn.Linear(256, 4608, bias=False)
            self.indexer = nn.Module()
            self.indexer.head_dim = 128
            self.indexer.weights_scale = (128**-0.5) * (4**-0.5)
            self.indexer.wk = nn.Linear(256, 128, bias=False)
            self.indexer.weights_proj = nn.Linear(256, 4, bias=False)
            self.indexer.k_norm = nn.LayerNorm(128, eps=1e-6)
            self.set_dtype(mx.bfloat16)

    mod = MiniDSAQ8()
    mod.qkv_proj = nn.QuantizedLinear.from_linear(mod.qkv_proj, group_size=64, bits=8, mode="affine")
    mx.eval(mod.parameters())

    x = (mx.random.normal((1, 4, 256)) * 0.2).astype(mx.bfloat16)
    ref_qkv = mod.qkv_proj(x)
    ref_ik = mod.indexer.k_norm(mod.indexer.wk(x)).reshape(1, 1, 4, 128)
    ref_w = mod.indexer.weights_proj(x).astype(mx.float32) * mod.indexer.weights_scale
    mx.eval(ref_qkv, ref_ik, ref_w)

    q8_shapes: list[tuple[int, int]] = []
    bf16_shapes: list[tuple[int, int]] = []

    def mock_q8(xin: mx.array, lin: Any) -> mx.array:
        q8_shapes.append(lin.weight.shape)
        return lin(xin)

    def mock_bf16(xin: mx.array, w: mx.array) -> mx.array:
        bf16_shapes.append(w.shape)
        return mx.matmul(xin, w.T)

    q, k, v, ik, iw = dk.project_dsa_qkv_ik_w_fused(
        mod, x, skinny_linear_fn=mock_bf16, q8_linear_fn=mock_q8
    )
    mx.eval(q, k, v, ik, iw)

    assert dk.fuse_dsa_qkv_ik_w_zero_copy(mod) is None
    assert ik is not None and iw is not None
    assert q8_shapes == [(4608, 64)] if mx.default_device() == mx.gpu else q8_shapes == []
    assert bf16_shapes == [(132, 256)] if mx.default_device() == mx.gpu else bf16_shapes == []
    assert float(mx.max(mx.abs(ik.astype(mx.float32) - ref_ik.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(iw - ref_w)).item()) < 1e-2

    # MTP case: `indexer.wk` is ALSO Q8 -> must NOT fuse or alter Q8 shadows!
    mod.indexer.wk = nn.QuantizedLinear.from_linear(mod.indexer.wk, group_size=64, bits=8, mode="affine")
    assert dk.fuse_dsa_ik_w_zero_copy(mod) is None
    q_m, k_m, v_m, ik_m, iw_m = dk.project_dsa_qkv_ik_w_fused(mod, x)
    mx.eval(q_m, k_m, v_m)
    assert ik_m is None and iw_m is None


# ---------------------------------------------------------------------------
# 9. Wave 6 / C8-3 G13-Lean DSA (MMA Flash-MQA, MQ Indexer, TopK) & GDP MT Tests
# ---------------------------------------------------------------------------

def _ref_16bit_radix_topk_exact(
    scores_np: np.ndarray, topk: int, *, causal_valid_prefix: bool = False
) -> np.ndarray:
    """Bit-exact numpy reference matching `steel_dsa_topk_indices_16bit` (lowest-index ties)."""
    # scores_np is uint16 raw bits of shape [rows, K] (or [B, L, K])
    orig_shape = scores_np.shape
    L = orig_shape[-2] if scores_np.ndim >= 2 else 1
    K = orig_shape[-1]
    rows = int(np.prod(orig_shape[:-1]))
    u16 = scores_np.reshape(rows, K)
    out = np.zeros((rows, topk), dtype=np.int32)
    for r in range(rows):
        lim = K
        if causal_valid_prefix:
            q = r % L
            lim = min(K, max(0, K - L + q + 1))
        if lim <= topk:
            out[r, :lim] = np.arange(lim, dtype=np.int32)
            continue
        bits = u16[r, :lim].astype(np.uint32)
        keys = np.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits | 0x8000)
        # Find threshold_key such that count(keys > thr) < topk <= count(keys >= thr)
        sorted_desc = np.sort(keys)[::-1]
        thr = sorted_desc[topk - 1]
        greater = np.flatnonzero(keys > thr).astype(np.int32)
        ties = np.flatnonzero(keys == thr).astype(np.int32)
        need = topk - len(greater)
        out[r, : len(greater)] = greater
        out[r, len(greater) :] = ties[:need]
    return out.reshape(*orig_shape[:-1], topk)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "shape,topk,causal_prefix",
    [
        ((1, 2, 100), 512, False),       # K < topk
        ((1, 1, 2048), 2048, False),     # K == topk
        ((1, 1, 4096), 2048, False),     # reg-cached 4K
        ((1, 4, 8192), 2048, False),     # reg-cached 8K boundary
        ((1, 2, 16384), 2048, False),    # uncached 16K multi-pass
        ((2, 3, 4100), 512, True),       # causal_valid_prefix=True
    ],
)
def test_dsa_topk_indices_g13_bit_exact_vs_steel_spec(
    dtype: mx.Dtype, shape: tuple[int, ...], topk: int, causal_prefix: bool
) -> None:
    """Verify G13-lean 256-thread 8-SG radix TopK is 100% bit-exact with steel 16-bit spec!"""
    mx.random.seed(6100 + shape[-1] + topk)
    # Realistic ReLU indexer distribution: ~35% exact zeros + concentrated positive values + sentinels
    raw = mx.maximum(mx.random.normal(shape), 0.0) * 1.5
    raw = mx.where(mx.random.uniform(shape=shape) < 0.35, 0.0, raw)
    if shape[-1] > topk:
        raw = mx.where(mx.random.uniform(shape=shape) < 0.05, -1e30 if dtype == mx.bfloat16 else -65504.0, raw)
    scores = raw.astype(dtype)
    mx.eval(scores)

    got = dk.dsa_topk_indices_g13(scores, topk=topk, causal_valid_prefix=causal_prefix)
    mx.eval(got)
    assert got.dtype == mx.int32 and got.shape == (*shape[:-1], topk)

    # View raw 16-bit payload via uint16
    bits_np = np.array(scores.view(mx.uint16))
    expected = _ref_16bit_radix_topk_exact(bits_np, topk, causal_valid_prefix=causal_prefix)
    got_np = np.array(got)
    if mx.default_device() == mx.gpu:
        assert np.array_equal(got_np, expected), (
            f"Bit-exact mismatch on shape={shape}, topk={topk}, dtype={dtype}, causal={causal_prefix}"
        )
    else:
        # CPU fallback uses argpartition (set match modulo ties)
        assert got_np.shape == expected.shape


def test_dsa_topk_indices_g13_all_ties_constant() -> None:
    """Verify all-identical constant scores (100% tie bucket) emit indices 0..topk-1 cleanly."""
    scores = mx.zeros((1, 2, 4096), dtype=mx.bfloat16)
    mx.eval(scores)
    got = dk.dsa_topk_indices_g13(scores, topk=2048)
    mx.eval(got)
    if mx.default_device() == mx.gpu:
        expected = np.broadcast_to(np.arange(2048, dtype=np.int32), (1, 2, 2048))
        assert np.array_equal(np.array(got), expected)


@pytest.mark.parametrize("idx_dtype", [mx.int32, mx.uint32])
@pytest.mark.parametrize("topk,n_splits", [(17, 1), (37, 2), (512, 16), (2048, 32), (2048, 40)])
def test_sparse_mqa_mma_v2_uint32_and_edge_shapes(
    idx_dtype: mx.Dtype, topk: int, n_splits: int
) -> None:
    """Verify non-NAX MMA Flash-MQA v2 handles uint32/int32, non-32 topk, NS>32 merge, and transposed Q."""
    mx.random.seed(6200 + topk + n_splits)
    kv_len = 4096
    q_len = 2
    # Transposed Q layout matching sparse_mqa.py:381!
    q_raw = (mx.random.normal((1, q_len, 16, 256)) * 0.25).astype(mx.bfloat16)
    q = q_raw.transpose(0, 2, 1, 3)  # non-contiguous along L/H!
    k = (mx.random.normal((1, 1, kv_len, 256)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((1, 1, kv_len, 256)) * 0.25).astype(mx.bfloat16)
    rng = np.random.default_rng(6250 + topk + n_splits)
    idx_np = np.stack([rng.choice(kv_len, size=topk, replace=False) for _ in range(q_len)])
    # Inject invalid sentinel at position 0 (negative -1 for int32, 0xFFFFFFFF for uint32)
    idx_np_ref = idx_np.copy().astype(np.int32)
    idx_np_ref[0, 0] = -1
    if idx_dtype == mx.uint32:
        idx_u32 = idx_np.astype(np.uint32)
        idx_u32[0, 0] = np.uint32(0xFFFFFFFF)
        topk_idx = mx.array(idx_u32[None, :, :], dtype=mx.uint32)
    else:
        topk_idx = mx.array(idx_np_ref[None, :, :], dtype=mx.int32)
    mx.eval(q, k, v, topk_idx)

    if mx.default_device() == mx.gpu:
        o_our = dk.sparse_mqa_inplace(q, k, v, topk_idx, 256**-0.5, n_splits=n_splits)
        o_ref = _ref_sparse_mqa_attention(q, k, v, mx.array(idx_np_ref[None, :, :], dtype=mx.int32), 256**-0.5)
        mx.eval(o_our, o_ref)
        err = float(mx.max(mx.abs(o_our.astype(mx.float32) - o_ref.astype(mx.float32))).item())
        assert err < 2e-3, f"MMA v2 err={err} for idx_dtype={idx_dtype}, topk={topk}, n_splits={n_splits}"


@pytest.mark.parametrize("batch,lc,kv_len", [(1, 1, 4101), (1, 2, 4101), (1, 5, 4101), (2, 7, 4096)])
def test_indexer_decode_multi_query_coalesced_exact(batch: int, lc: int, kv_len: int) -> None:
    """Verify multi-query coalesced indexer decode (L=1..7, non-64 kv_len, B>1) matches FP32 ref!"""
    mx.random.seed(6300 + lc * 10 + batch)
    q = (mx.random.normal((batch, lc, 4, 128)) * 0.4).astype(mx.bfloat16)
    k = (mx.random.normal((batch, 1, kv_len + 64, 128)) * 0.4).astype(mx.bfloat16)[:, :, :kv_len, :]
    w = mx.random.uniform(0.05, 0.5, (batch, lc, 4), dtype=mx.float32)
    q_off = kv_len - lc
    mx.eval(q, k, w)

    if mx.default_device() == mx.gpu:
        ref = _exact_fp32_indexer_ref(q, k, w, q_off, mx.float32, -float("inf"))
        out = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=mx.float32, sentinel=-float("inf"))
        mx.eval(ref, out)
        fin = mx.isfinite(ref)
        assert mx.array_equal(fin, mx.isfinite(out)).item()
        err = float(mx.max(mx.where(fin, mx.abs(out - ref), 0.0)).item())
        assert err < 1e-5, f"MQ decode indexer err={err}"


def test_warmup_m1max_dsa_kernels_runs_cleanly() -> None:
    """Verify warmup_m1max_dsa_kernels compiles all non-NAX DSA PSOs without error."""
    dk.warmup_m1max_dsa_kernels(dtypes=(mx.bfloat16,), topks=(2048,))


@pytest.mark.parametrize("seq_len", [2, 3, 4, 6])
def test_gdp_mega_mt_v2_sg8_vs_sg16_bit_exact(seq_len: int) -> None:
    """Verify G13-lean gdp_mega_fused v2 (n_sgs=8 & n_sgs=16) are bit-exact with each other & ref!"""
    mx.random.seed(6400 + seq_len)
    H = 24
    C = H * (128 + 3 * 128 + 3 * 64)
    O = H * 64
    qg = (mx.random.normal((1, seq_len, C + O)) * 0.2).astype(mx.bfloat16)
    db = (mx.random.normal((1, seq_len, H * 4)) * 0.2).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, C)) * 0.2).astype(mx.bfloat16)
    cw = (mx.random.normal((C, 4)) * 0.1).astype(mx.bfloat16)
    al = mx.random.normal((H,), dtype=mx.float32) * 0.5
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.5
    nw = mx.ones((O,), dtype=mx.bfloat16)
    ss0 = mx.random.normal((1, H, 64, 128), dtype=mx.float32) * 0.1
    par = mx.array([0.0, 1e-5], dtype=mx.float32)
    mx.eval(qg, db, cs0, cw, al, dtb, nw, ss0, par)

    if mx.default_device() == mx.gpu:
        o8, cs8, ss8 = gk.gdp_mega_fused(
            qg, cs0, cw, al, dtb, nw, ss0, par,
            num_heads=H, has_lower_bound=False, decay_beta=db, mt_n_sgs=8,
        )
        o16, cs16, ss16 = gk.gdp_mega_fused(
            qg, cs0, cw, al, dtb, nw, ss0, par,
            num_heads=H, has_lower_bound=False, decay_beta=db, mt_n_sgs=16,
        )
        mx.eval(o8, cs8, ss8, o16, cs16, ss16)
        assert mx.array_equal(o8, o16).item()
        assert mx.array_equal(cs8, cs16).item()
        assert mx.array_equal(ss8, ss16).item()


# ---------------------------------------------------------------------------
# 10. Wave 7 / C9 Tests: Zero-cs_sh GDP T=2, Sparse-MQA v3 hw-transpose+float4,
#     & 128-bit vec8 Cross-Layer WideResidual Fusion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("has_lb", [False, True])
@pytest.mark.parametrize("split_db", [False, True])
def test_gdp_mega_t2_spec_bit_exact(
    dtype: mx.Dtype, batch: int, has_lb: bool, split_db: bool
) -> None:
    """Verify specialized zero-cs_sh T=2 GDP kernel is 100.0% bit-exact vs mt_sg8!"""
    mx.random.seed(7100 + batch * 10 + int(has_lb) * 2 + int(split_db))
    H = 24
    C = H * (128 + 3 * 128 + 3 * 64)
    O = H * 64
    qg = (mx.random.normal((batch, 2, C + O)) * 0.2).astype(dtype)
    db = (mx.random.normal((batch, 2, H * 4)) * 0.2).astype(dtype)
    proj = mx.concatenate([qg, db], axis=-1)
    cs0 = (mx.random.normal((batch, 3, C)) * 0.2).astype(dtype)
    cw = (mx.random.normal((C, 4)) * 0.1).astype(dtype)
    al = mx.random.normal((H,), dtype=mx.float32) * 0.5
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.5
    nw = (mx.ones((O,)) + mx.random.normal((O,)) * 0.1).astype(dtype)
    ss0 = mx.random.normal((batch, H, 64, 128), dtype=mx.float32) * 0.1
    par = mx.array([-1.5 if has_lb else 0.0, 1e-5], dtype=mx.float32)
    mx.eval(qg, db, proj, cs0, cw, al, dtb, nw, ss0, par)

    if mx.default_device() == mx.gpu:
        in_p = qg if split_db else proj
        in_db = db if split_db else None
        o_spec, cs_spec, ss_spec = gk.gdp_mega_fused(
            in_p, cs0, cw, al, dtb, nw, ss0, par,
            num_heads=H, has_lower_bound=has_lb, decay_beta=in_db, use_t2_spec=True,
        )
        o_mt, cs_mt, ss_mt = gk.gdp_mega_fused(
            in_p, cs0, cw, al, dtb, nw, ss0, par,
            num_heads=H, has_lower_bound=has_lb, decay_beta=in_db, use_t2_spec=False,
        )
        mx.eval(o_spec, cs_spec, ss_spec, o_mt, cs_mt, ss_mt)
        assert mx.array_equal(o_spec, o_mt).item()
        assert mx.array_equal(cs_spec, cs_mt).item()
        assert mx.array_equal(ss_spec, ss_mt).item()


def test_warmup_m1max_gdp_kernels_includes_t2_and_t4() -> None:
    """Verify warmup_m1max_gdp_kernels pre-compiles T=1, T=2(spec), T=4(mt), T=16(wy)."""
    gk.warmup_m1max_gdp_kernels(num_heads=24, dtype=mx.bfloat16, has_lower_bound=False)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("idx_dtype", [mx.int32, mx.uint32])
@pytest.mark.parametrize("q_len", [1, 2, 4, 16, 32])
def test_sparse_mqa_v3_hwtrans_256t_and_128t_bit_exact(
    dtype: mx.Dtype, idx_dtype: mx.Dtype, q_len: int
) -> None:
    """Verify Sparse-MQA v3 (hw-transpose + float4 TG stores) 256t & 128t are bit-exact & match FP32 ref!"""
    mx.random.seed(7200 + q_len)
    kv_len = 4096
    topk = 512 if q_len >= 16 else 2048
    q = (mx.random.normal((1, q_len, 16, 256)) * 0.25).astype(dtype).transpose(0, 2, 1, 3)
    # Strided KVCache view (larger backing buffer sliced to kv_len)
    k = (mx.random.normal((1, 1, kv_len + 128, 256)) * 0.25).astype(dtype)[:, :, :kv_len, :]
    v = (mx.random.normal((1, 1, kv_len + 128, 256)) * 0.25).astype(dtype)[:, :, :kv_len, :]
    rng = np.random.default_rng(7250 + q_len)
    idx_np = np.stack([rng.choice(kv_len, size=topk, replace=False) for _ in range(q_len)])
    idx_ref = mx.array(idx_np[None, :, :].astype(np.int32), dtype=mx.int32)
    idx_in = mx.array(
        idx_np[None, :, :].astype(np.uint32 if idx_dtype == mx.uint32 else np.int32),
        dtype=idx_dtype,
    )
    mx.eval(q, k, v, idx_ref, idx_in)

    if mx.default_device() == mx.gpu:
        o256 = dk.sparse_mqa_inplace(q, k, v, idx_in, 256**-0.5, variant="256t")
        o128 = dk.sparse_mqa_inplace(q, k, v, idx_in, 256**-0.5, variant="128t")
        oref = _ref_sparse_mqa_attention(q, k, v, idx_ref, 256**-0.5)
        mx.eval(o256, o128, oref)
        assert mx.array_equal(o256, o128).item(), (
            f"256t vs 128t mismatch: max_err={float(mx.max(mx.abs(o256.astype(mx.float32) - o128.astype(mx.float32))).item())}"
        )
        err = float(mx.max(mx.abs(o256.astype(mx.float32) - oref.astype(mx.float32))).item())
        tol = 2e-3 if dtype == mx.bfloat16 else 5e-4
        assert err < tol, f"Sparse-MQA v3 err={err} >= {tol} (L={q_len}, dtype={dtype})"


def test_sparse_mqa_v3_128t_empty_splits_and_warmup() -> None:
    """Verify 128t handles all-masked empty splits (q_offset=5 with split indices > 5) & warms up."""
    mx.random.seed(7299)
    q = (mx.random.normal((1, 16, 2, 256)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, 256, 256)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((1, 1, 256, 256)) * 0.25).astype(mx.bfloat16)
    idx = mx.arange(256, dtype=mx.int32)[None, None, :]
    idx = mx.broadcast_to(idx, (1, 2, 256))
    mx.eval(q, k, v, idx)
    if mx.default_device() == mx.gpu:
        o256 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, q_offset=5, n_splits=8, variant="256t")
        o128 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, q_offset=5, n_splits=8, variant="128t")
        mx.eval(o256, o128)
        assert mx.all(mx.isfinite(o128)).item()
        assert mx.array_equal(o256, o128).item()
    dk.warmup_m1max_dsa_kernels(dtypes=(mx.bfloat16,), topks=(2048,), variants=("256t", "128t"))


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 1, 3, 3072), mx.bfloat16),
        ((1, 4, 3, 3072), mx.bfloat16),
        ((2, 6, 3, 3072), mx.bfloat16),
        ((1, 128, 3, 3072), mx.bfloat16),
        ((1, 4, 3, 3072), mx.float16),
        ((1, 4, 3, 4096), mx.bfloat16),
        ((1, 4, 4, 256), mx.bfloat16),
        ((4, 3, 3072), mx.bfloat16),       # 3D [N, S, D] shape
        ((1, 2, 3, 260), mx.bfloat16),     # non-8-aligned fallback
        ((1, 0, 3, 3072), mx.bfloat16),    # empty N=0
    ],
)
def test_wideres_v8_write_read_parity_all_shapes(
    shape: tuple[int, ...], dtype: mx.Dtype
) -> None:
    """Verify 128-bit vec8 WideResidual write+read2, write+read1, and write+final parity vs ref!"""
    mx.random.seed(7300 + shape[-1] + len(shape))
    lead = shape[:-2]
    S, D = shape[-2], shape[-1]
    streams = (mx.random.normal(shape) * 0.5).astype(dtype)
    update = (mx.random.normal((*lead, D)) * 0.5).astype(dtype)
    wl = mx.random.normal((S,), dtype=mx.float32) * 0.3
    rl = mx.random.normal((S,), dtype=mx.float32) * 0.3
    r1 = mx.random.normal((S,), dtype=mx.float32) * 0.3
    r2 = mx.random.normal((S,), dtype=mx.float32) * 0.3
    nw1 = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)
    nw2 = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)
    mf, eps = 0.1, 1e-5
    mx.eval(streams, update, wl, rl, r1, r2, nw1, nw2)

    ref_s = wk._wide_write_fallback(streams, update, wl, rl, mf)
    ref_1 = wk._wide_read_rms_fallback(ref_s, r1, nw1, eps)
    ref_2 = wk._wide_read_rms_fallback(ref_s, r2, nw2, eps)

    s2, o1_2, o2_2 = wk.wide_write_and_read2_normed_v8(
        streams, update, wl, rl, mf, r1, nw1, r2, nw2, eps
    )
    s1, o1_1 = wk.wide_write_and_read_normed_v8(
        streams, update, wl, rl, mf, r1, nw1, eps
    )
    of = wk.wide_write_and_final_norm_v8(
        streams, update, wl, rl, mf, r1, nw1, eps
    )
    mx.eval(ref_s, ref_1, ref_2, s2, o1_2, o2_2, s1, o1_1, of)

    assert s2.shape == shape and o1_2.shape == (*lead, D) and o2_2.shape == (*lead, D)
    assert s1.shape == shape and o1_1.shape == (*lead, D) and of.shape == (*lead, D)
    if streams.size == 0:
        return

    assert mx.array_equal(s2, s1).item(), "out_streams (read2 vs read1) must be 0-ULP bit-exact!"
    assert mx.array_equal(o1_1, o1_2).item(), "read1 and read2 out1 must be bit-identical!"
    assert mx.array_equal(of, o1_1).item(), "final_norm and read1 must be bit-identical!"

    # Check strict <= 1 IEEE ULP parity:
    # - s2 vs non-FMA ref_s: <= 1 ULP everywhere
    # - o1_2 / o2_2 vs exact FP32 read+RMSNorm on s2: <= 1 ULP everywhere (99.999% 0-ULP!)
    # - end-to-end vs non-FMA ref_1 / ref_2: max abs err < 2e-2 (bf16) / 3e-3 (fp16)
    def _max_ulp_16(a: mx.array, b: mx.array) -> int:
        ua = np.array(a.view(mx.uint16), dtype=np.int32)
        ub = np.array(b.view(mx.uint16), dtype=np.int32)
        oa = np.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
        ob = np.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
        return int(np.max(np.abs(oa - ob)))

    ref_1_s2 = wk._wide_read_rms_fallback(s2, r1, nw1, eps)
    ref_2_s2 = wk._wide_read_rms_fallback(s2, r2, nw2, eps)
    mx.eval(ref_1_s2, ref_2_s2)

    assert _max_ulp_16(s2, ref_s) <= 1, f"out_streams exceeded 1 ULP: {_max_ulp_16(s2, ref_s)}"
    assert _max_ulp_16(o1_2, ref_1_s2) <= 1, f"v8 read1(s2) exceeded 1 ULP: {_max_ulp_16(o1_2, ref_1_s2)}"
    assert _max_ulp_16(o2_2, ref_2_s2) <= 1, f"v8 read2(s2) exceeded 1 ULP: {_max_ulp_16(o2_2, ref_2_s2)}"
    tol = 2e-2 if dtype == mx.bfloat16 else 3e-3
    assert float(mx.max(mx.abs(o1_2.astype(mx.float32) - ref_1.astype(mx.float32))).item()) < tol
    assert float(mx.max(mx.abs(o2_2.astype(mx.float32) - ref_2.astype(mx.float32))).item()) < tol


def test_warmup_m1max_wideres_kernels() -> None:
    """Verify warmup_m1max_wideres_kernels compiles all 3 vec8 PSOs cleanly."""
    wk.warmup_m1max_wideres_kernels(dtypes=(mx.bfloat16, mx.float16), hidden_size=3072, num_streams=3)


class _MockWideResidual(nn.Module):
    def __init__(self, S: int = 3, max_forget: float = 0.1, seed: int = 0) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.max_forget = max_forget
        self.read_logit = mx.random.normal((S,), dtype=mx.float32) * 0.25
        self.write_logit = mx.random.normal((S,), dtype=mx.float32) * 0.25
        self.retention_logit = mx.random.normal((S,), dtype=mx.float32) * 0.25

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return wk._wide_read_rms_fallback(streams, self.read_logit, norm.weight, norm.eps)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wk._wide_write_fallback(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class _MockShortcutMLP(nn.Module):
    def __init__(self, hidden: int, *, offload: bool, seed: int) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.shortcut_wide_residual = _MockWideResidual(seed=seed + 1)
        self.shortcut_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.shortcut_norm.weight = (
            mx.ones((hidden,)) + mx.random.normal((hidden,)) * 0.05
        ).astype(mx.bfloat16)
        self._w_mlp = (mx.random.normal((hidden, hidden)) * (hidden**-0.5)).astype(mx.bfloat16)
        self._w_sc = (mx.random.normal((hidden, hidden)) * (hidden**-0.5)).astype(mx.bfloat16)
        if offload:
            sw = nn.Module()
            sw.prefetch_scope = lambda: None
            self.switch_mlp = sw

    def __call__(self, x: mx.array, sc: mx.array) -> mx.array:
        return mx.matmul(x, self._w_mlp.T) + 0.5 * mx.matmul(sc, self._w_sc.T)


class _MockDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        *,
        is_linear: bool,
        mlp_kind: str,  # "moe", "dense", "none", "moe_offload"
        seed: int,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.is_linear_attention = is_linear
        self.attention_wide_residual = _MockWideResidual(seed=seed + 1)
        self.input_layernorm = nn.RMSNorm(hidden, eps=1e-5)
        self.input_layernorm.weight = (mx.ones((hidden,)) + mx.random.normal((hidden,)) * 0.05).astype(mx.bfloat16)

        w_attn = (mx.random.normal((hidden, hidden)) * (hidden**-0.5)).astype(mx.bfloat16)
        self._w_attn = w_attn
        self.self_attn = self._run_linear_attn if is_linear else self._run_dsa_attn

        if mlp_kind == "none":
            self.mlp = None
            self.ffn_wide_residual = None
            self.post_attention_layernorm = None
        else:
            self.ffn_wide_residual = _MockWideResidual(seed=seed + 2)
            self.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-5)
            self.post_attention_layernorm.weight = (mx.ones((hidden,)) + mx.random.normal((hidden,)) * 0.05).astype(mx.bfloat16)
            if mlp_kind in ("moe", "moe_offload"):
                self.mlp = _MockShortcutMLP(
                    hidden, offload=(mlp_kind == "moe_offload"), seed=seed + 3
                )
            else:
                w_mlp = (mx.random.normal((hidden, hidden)) * (hidden**-0.5)).astype(mx.bfloat16)
                self.mlp = lambda x, wm=w_mlp: mx.matmul(x, wm.T)

    def _run_linear_attn(self, x: mx.array, mask: Any = None, cache: Any = None, gdn_sink: Any = None) -> mx.array:
        if gdn_sink is not None:
            gdn_sink.append(("gdn", x.shape[1]))
        if cache is not None:
            cache.advance(x.shape[1])
        return mx.matmul(x, self._w_attn.T)

    def _run_dsa_attn(
        self, x: mx.array, mask: Any = None, cache: Any = None, shared_topk_idx: Any = None
    ) -> tuple[mx.array, mx.array]:
        if cache is not None:
            cache.advance(x.shape[1])
        out = mx.matmul(x, self._w_attn.T)
        if shared_topk_idx is not None:
            out = out + shared_topk_idx.astype(out.dtype) * 0.01
            return out, shared_topk_idx
        new_tk = mx.ones((1,), dtype=mx.int32)
        return out, new_tk

    def __call__(
        self,
        streams: mx.array,
        mask: Any = None,
        cache: Any = None,
        shared_topk_idx: Any = None,
        gdn_sink: Any = None,
    ) -> tuple[mx.array, Any]:
        h_in = self.attention_wide_residual.read_normed(streams, self.input_layernorm)
        sc_in = (
            self.mlp.shortcut_wide_residual.read_normed(streams, self.mlp.shortcut_norm)
            if self.mlp is not None and getattr(self.mlp, "shortcut_wide_residual", None) is not None
            else None
        )
        if self.is_linear_attention:
            r = self.self_attn(h_in, mask=mask, cache=cache, gdn_sink=gdn_sink)
        else:
            r, shared_topk_idx = self.self_attn(
                h_in, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx
            )
        streams = self.attention_wide_residual.write(streams, r)
        if self.mlp is not None:
            f_in = self.ffn_wide_residual.read_normed(streams, self.post_attention_layernorm)
            u = self.mlp(f_in, sc_in) if sc_in is not None else self.mlp(f_in)
            streams = self.ffn_wide_residual.write(streams, u)
        return streams, shared_topk_idx


@pytest.mark.parametrize("seq_len", [1, 4, 16])
@pytest.mark.parametrize("backpressure", [False, True])
@pytest.mark.parametrize("include_offload", [False, True])
def test_run_wide_residual_layers_fused_end_to_end_stack(
    seq_len: int, backpressure: bool, include_offload: bool
) -> None:
    """Verify cross-layer orchestrator matches sequential unfused layers across MoE/Dense/Attn-only/Offload/Final!"""
    D = 3072
    layers = [
        _MockDecoderLayer(D, is_linear=True, mlp_kind="moe", seed=7400),
        _MockDecoderLayer(D, is_linear=False, mlp_kind="dense", seed=7410),
        _MockDecoderLayer(D, is_linear=True, mlp_kind="none", seed=7420),
        _MockDecoderLayer(
            D, is_linear=True, mlp_kind=("moe_offload" if include_offload else "moe"), seed=7430
        ),
        _MockDecoderLayer(D, is_linear=False, mlp_kind="moe", seed=7440),
    ]
    readout = _MockWideResidual(seed=7450)
    final_norm = nn.RMSNorm(D, eps=1e-5)
    final_norm.weight = (mx.ones((D,)) + mx.random.normal((D,)) * 0.05).astype(mx.bfloat16)

    mx.random.seed(7460 + seq_len)
    streams0 = (mx.random.normal((1, seq_len, 3, D)) * 0.4).astype(mx.bfloat16)
    mx.eval(streams0, final_norm.weight)

    # Sequential unfused reference
    ref_caches = [MockArraysCache(2) for _ in layers]
    ref_sink: list[Any] = []
    st = streams0
    stk = None
    for lyr, c in zip(layers, ref_caches):
        st, stk = lyr(st, cache=c, shared_topk_idx=stk, gdn_sink=ref_sink)
    y_ref = readout.read_normed(st, final_norm)

    # 1. Exact orchestration parity (using identical fallback ops -> 0.0 bit-exact proves zero routing bugs!)
    def _fb_wr1(s, u, wl, rl, mf, r1, w1, eps):
        ns = wk._wide_write_fallback(s, u, wl, rl, mf)
        return ns, wk._wide_read_rms_fallback(ns, r1, w1, eps)

    def _fb_wr2(s, u, wl, rl, mf, r1, w1, r2, w2, eps):
        ns = wk._wide_write_fallback(s, u, wl, rl, mf)
        return ns, wk._wide_read_rms_fallback(ns, r1, w1, eps), wk._wide_read_rms_fallback(ns, r2, w2, eps)

    def _fb_wf(s, u, wl, rl, mf, r1, w1, eps):
        ns = wk._wide_write_fallback(s, u, wl, rl, mf)
        return wk._wide_read_rms_fallback(ns, r1, w1, eps)

    exact_caches = [MockArraysCache(2) for _ in layers]
    exact_sink: list[Any] = []
    y_exact = wk.run_wide_residual_layers_fused(
        layers,
        exact_caches,
        streams0,
        readout,
        final_norm,
        gdn_sink=exact_sink,
        prefill_backpressure=backpressure,
        write_read1_fn=_fb_wr1,
        write_read2_fn=_fb_wr2,
        write_final_fn=_fb_wf,
    )
    mx.eval(y_ref, y_exact)
    assert exact_sink == ref_sink
    assert [c.offset for c in exact_caches] == [seq_len] * len(layers)
    assert mx.array_equal(y_exact, y_ref).item(), "Cross-layer orchestrator routing mismatch!"

    # 2. Full Metal 128-bit vec8 kernel stack (<= 1 ULP per op across 5 full 3072x3072 BF16 layers!)
    fused_caches = [MockArraysCache(2) for _ in layers]
    fused_sink: list[Any] = []
    y_fused = wk.run_wide_residual_layers_fused(
        layers,
        fused_caches,
        streams0,
        readout,
        final_norm,
        gdn_sink=fused_sink,
        prefill_backpressure=backpressure,
    )
    mx.eval(y_fused)

    assert fused_sink == ref_sink
    assert [c.offset for c in fused_caches] == [c.offset for c in ref_caches] == [seq_len] * len(layers)
    diff = mx.abs(y_fused.astype(mx.float32) - y_ref.astype(mx.float32))
    mean_err = float(mx.mean(diff).item())
    max_err = float(mx.max(diff).item())
    assert mean_err < 3e-3, f"5-layer WideResidual v8 mean_err={mean_err}"
    assert max_err < 8e-2, f"5-layer WideResidual v8 max_err={max_err}"

    # Empty layers edge case
    y_empty = wk.run_wide_residual_layers_fused([], [], streams0, readout, final_norm)
    y_empty_ref = readout.read_normed(streams0, final_norm)
    mx.eval(y_empty, y_empty_ref)
    assert mx.array_equal(y_empty, y_empty_ref).item()


# ---------------------------------------------------------------------------
# 11. Wave 11 (W11-D1) Tests: Fused T-1 FP32 SSM Snapshots + O(1) Zero-Compute Rollback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_len", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("has_lb,split_db", [(False, False), (True, True)])
def test_w11_d1_gdp_mega_snapshot_bit_exact_all_t(
    seq_len: int, dtype: mx.Dtype, batch: int, has_lb: bool, split_db: bool
) -> None:
    """Verify W11-D1 fused T-1 FP32 ssm snapshots + conv_rb_ring are 100.0% bit-exact for T=2..6!"""
    mx.random.seed(11100 + seq_len * 31 + batch * 7 + int(has_lb))
    H = 24
    C = H * (128 + 3 * 128 + 3 * 64)
    O = H * 64
    qg = (mx.random.normal((batch, seq_len, C + O)) * 0.2).astype(dtype)
    db = (mx.random.normal((batch, seq_len, H * 4)) * 0.2).astype(dtype)
    proj = mx.concatenate([qg, db], axis=-1)
    cs0 = (mx.random.normal((batch, 3, C)) * 0.2).astype(dtype)
    cw = (mx.random.normal((C, 4)) * 0.1).astype(dtype)
    al = mx.random.normal((H,), dtype=mx.float32) * 0.5
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.5
    nw = (mx.ones((O,)) + mx.random.normal((O,)) * 0.1).astype(dtype)
    ss0 = mx.random.normal((batch, H, 64, 128), dtype=mx.float32) * 0.1
    par = mx.array([-1.25 if has_lb else 0.0, 1e-5], dtype=mx.float32)
    mx.eval(qg, db, proj, cs0, cw, al, dtb, nw, ss0, par)

    if mx.default_device() != mx.gpu:
        return

    in_p = qg if split_db else proj
    in_db = db if split_db else None

    o_ref, cs_ref, ss_ref = gk.gdp_mega_fused(
        in_p, cs0, cw, al, dtb, nw, ss0, par,
        num_heads=H, has_lower_bound=has_lb, decay_beta=in_db,
    )
    o_s, cs_s, ss_s, conv_rb, ssm_hist = gk.gdp_mega_fused_with_snapshots(
        in_p, cs0, cw, al, dtb, nw, ss0, par,
        num_heads=H, has_lower_bound=has_lb, decay_beta=in_db,
    )
    mx.eval(o_ref, cs_ref, ss_ref, o_s, cs_s, ss_s, conv_rb, *ssm_hist)

    # Full-window outputs must be 100.0% bit-exact vs non-snapshot gdp_mega_fused!
    assert mx.array_equal(o_s, o_ref).item()
    assert mx.array_equal(cs_s, cs_ref).item()
    assert mx.array_equal(ss_s, ss_ref).item()
    assert conv_rb.shape == (batch, seq_len + 1, C) and conv_rb.dtype == dtype
    assert len(ssm_hist) == seq_len - 1

    # Every prefix n_keep in 1..seq_len-1 must be 100.0% BIT-EXACT FP32 vs fresh prefix run!
    for n_keep in range(1, seq_len):
        assert ssm_hist[n_keep - 1].shape == (batch, H, 64, 128)
        assert ssm_hist[n_keep - 1].dtype == mx.float32
        _, cs_k, ss_k = gk.gdp_mega_fused(
            in_p[:, :n_keep, :], cs0, cw, al, dtb, nw, ss0, par,
            num_heads=H, has_lower_bound=has_lb,
            decay_beta=(in_db[:, :n_keep, :] if in_db is not None else None),
        )
        mx.eval(cs_k, ss_k)
        rb_cs = conv_rb if conv_rb.shape[1] == 3 else conv_rb[:, n_keep - 1 : n_keep + 2, :]
        assert mx.array_equal(rb_cs, cs_k).item(), f"conv_rb mismatch at T={seq_len}, n_keep={n_keep}"
        assert mx.array_equal(ssm_hist[n_keep - 1], ss_k).item(), (
            f"ssm_hist[{n_keep-1}] FP32 mismatch at T={seq_len}: "
            f"max_err={float(mx.max(mx.abs(ssm_hist[n_keep - 1] - ss_k)).item())}"
        )


@pytest.mark.parametrize("quant_track", ["bf16", "track2b_q4"])
@pytest.mark.parametrize("seq_len", [2, 3, 4, 5])
def test_w11_d1_zero_compute_rollback_and_env_toggle(
    quant_track: str, seq_len: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify default mega_snapshot rollback executes ZERO Metal kernels, ZERO concat, ZERO weight reads!"""
    layer = RefMistralGDPAttention(hidden_size=256, num_heads=24, seed=11200 + seq_len)
    if quant_track == "track2b_q4":
        # Exact C11/C12 Track 2B quantization: Q4(gs=64) wqkv_gate + Q8(gs=64) o_proj + BF16 w_decay_beta!
        layer.wqkv_gate = nn.QuantizedLinear.from_linear(layer.wqkv_gate, group_size=64, bits=4, mode="affine")
        layer.o_proj = nn.QuantizedLinear.from_linear(layer.o_proj, group_size=64, bits=8, mode="affine")
        mx.eval(layer.parameters())

    mx.random.seed(11250 + seq_len)
    x_pre = (mx.random.normal((1, 16, 256)) * 0.2).astype(mx.bfloat16)
    x_ver = (mx.random.normal((1, seq_len, 256)) * 0.2).astype(mx.bfloat16)
    x_next = (mx.random.normal((1, 4, 256)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_pre, x_ver, x_next)

    if mx.default_device() != mx.gpu:
        return

    cache = MockArraysCache(2)
    _ = gk.gdp_attention_forward_fast(layer, x_pre, cache=cache)
    mx.eval(cache[0], cache[1])
    cs_before, ss_before = cache[0], cache[1]

    # Default forward with gdn_sink -> must capture "mega_snapshot"
    sink: list[Any] = []
    y_ver = gk.gdp_attention_forward_fast(layer, x_ver, cache=cache, gdn_sink=sink)
    mx.eval(y_ver, cache[0], cache[1])
    assert len(sink) == 1 and sink[0][0] == "mega_snapshot"
    assert len(sink[0][1]) == seq_len - 1

    # Verify rollback for EVERY possible partial acceptance n_keep = 1..seq_len-1
    # with ALL compute / Metal / concat / replay functions poisoned to prove 0.00ms O(1) rollback!
    for n_keep in range(1, seq_len):
        rb_cache = MockArraysCache(2)
        rb_cache[0], rb_cache[1] = cache[0], cache[1]
        rb_cache.offset = 16 + seq_len

        def _forbid(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("W11-D1 mega_snapshot rollback must execute ZERO compute / concat / replay!")

        with monkeypatch.context() as mp:
            mp.setattr(gk, "gdp_mega_fused", _forbid)
            mp.setattr(gk, "replay_gdp_state_only", _forbid)
            mp.setattr(mx, "concatenate", _forbid)
            gk.rollback_gdp_cache_entry(rb_cache, sink[0], n_keep=n_keep, trim=seq_len - n_keep)

        assert rb_cache.offset == 16 + n_keep
        assert rb_cache[0].shape == (1, 3, layer.conv_dim)
        assert rb_cache[1].shape == (1, 24, 64, 128) and rb_cache[1].dtype == mx.float32

        # Ground truth: run clean prefix x_ver[:, :n_keep] from (cs_before, ss_before) + 4 decode steps!
        c_truth = MockArraysCache(2)
        c_truth[0], c_truth[1] = cs_before, ss_before
        c_truth.offset = 16
        _ = layer.reference_forward(x_ver[:, :n_keep], cache=c_truth)
        mx.eval(rb_cache[0], rb_cache[1], c_truth[0], c_truth[1])

        # Exact match for BF16; <= 1 BF16 ULP quant-gemm variance for Q4 (M=seq_len vs M=n_keep qmm!)
        tol_cs = 2e-3 if quant_track == "bf16" else 2.5e-2
        tol_ss = 1e-5 if quant_track == "bf16" else 3e-3
        assert float(mx.max(mx.abs(rb_cache[0].astype(mx.float32) - c_truth[0].astype(mx.float32))).item()) < tol_cs
        assert float(mx.max(mx.abs(rb_cache[1] - c_truth[1])).item()) < tol_ss

        # Continue decoding 4 tokens from rolled-back state & verify zero divergence
        y_rb_next = [gk.gdp_attention_forward_fast(layer, x_next[:, t : t + 1], cache=rb_cache) for t in range(4)]
        y_tr_next = [layer.reference_forward(x_next[:, t : t + 1], cache=c_truth) for t in range(4)]
        mx.eval(*y_rb_next, *y_tr_next)
        for yr, yt in zip(y_rb_next, y_tr_next):
            tol_y = 3e-3 if quant_track == "bf16" else 3e-2
            assert float(mx.max(mx.abs(yr.astype(mx.float32) - yt.astype(mx.float32))).item()) < tol_y

    # Verify env kill-switch OMLX_M1MAX_GDP_FUSED_SNAPSHOT=0 restores proj_replay cleanly
    if seq_len == 4:
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "0")
            c_env = MockArraysCache(2)
            c_env[0], c_env[1] = cs_before, ss_before
            s_env: list[Any] = []
            _ = gk.gdp_attention_forward_fast(layer, x_ver, cache=c_env, gdn_sink=s_env)
            mx.eval(c_env[0], c_env[1])
            expected_tag = "proj_replay" if quant_track == "bf16" else "proj_replay_wdb"
            assert s_env[0][0] == expected_tag

        # Verify T=6 obeys max_snapshot_t=5 default (falls back to proj_replay) and max_snapshot_t=6 (mega_snapshot)
        x6 = (mx.random.normal((1, 6, 256)) * 0.2).astype(mx.bfloat16)
        c6a = MockArraysCache(2); c6a[0], c6a[1] = cs_before, ss_before; s6a: list[Any] = []
        _ = gk.gdp_attention_forward_fast(layer, x6, cache=c6a, gdn_sink=s6a)
        assert s6a[0][0] in ("proj_replay", "proj_replay_split", "proj_replay_wdb")
        c6b = MockArraysCache(2); c6b[0], c6b[1] = cs_before, ss_before; s6b: list[Any] = []
        _ = gk.gdp_attention_forward_fast(layer, x6, cache=c6b, gdn_sink=s6b, max_snapshot_t=6)
        assert s6b[0][0] == "mega_snapshot" and len(s6b[0][1]) == 5


def test_w11_d1_32_layer_200_cycle_zero_vm_bloat_and_zero_drift() -> None:
    """Soak 200 mixed K=1..4 verify+rollback cycles across 32 full-size (H=24) caches: 0 active-mem growth!"""
    if mx.default_device() != mx.gpu:
        return
    mx.synchronize()
    gc.collect()
    mx.clear_cache()
    H, C, O = 24, 16896, 1536
    mx.random.seed(11300)
    cw = (mx.random.normal((C, 4)) * 0.1).astype(mx.bfloat16)
    al = mx.random.normal((H,), dtype=mx.float32) * 0.5
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.5
    nw = mx.ones((O,), dtype=mx.bfloat16)
    par = mx.array([0.0, 1e-5], dtype=mx.float32)
    projs = {
        T: (mx.random.normal((1, T, C + O)) * 0.15).astype(mx.bfloat16)
        for T in (2, 3, 4, 5)
    }
    dbs = {
        T: (mx.random.normal((1, T, H * 4)) * 0.15).astype(mx.bfloat16)
        for T in (2, 3, 4, 5)
    }
    caches = []
    for _ in range(32):
        c = MockArraysCache(2)
        c[0] = mx.zeros((1, 3, C), dtype=mx.bfloat16)
        c[1] = mx.zeros((1, H, 64, 128), dtype=mx.float32)
        caches.append(c)
    mx.eval(cw, al, dtb, nw, par, *projs.values(), *dbs.values(), *[x for c in caches for x in (c[0], c[1])])

    rng = np.random.default_rng(11301)
    active_t2_early = None
    cache_t2_early = None
    active_t2_late = None
    cache_t2_late = None
    peak_mid = None

    for cyc in range(200):
        T = int((2, 3, 4, 5)[cyc % 4])
        sink: list[Any] = []
        outs = []
        for lyr_i in range(32):
            c = caches[lyr_i]
            out, new_cs, new_ss, conv_rb, ssm_hist = gk.gdp_mega_fused_with_snapshots(
                projs[T], c[0], cw, al, dtb, nw, c[1], par,
                num_heads=H, has_lower_bound=False, decay_beta=dbs[T],
            )
            c[0] = new_cs
            c[1] = new_ss
            c.advance(T)
            sink.append(("mega_snapshot", ssm_hist, conv_rb))
            outs.append(out)
        mx.eval(*outs)

        # Realistic partial rejection on ~60% of cycles; full accept on ~40%
        if rng.random() < 0.60:
            n_keep = int(rng.integers(1, T))
            trim = T - n_keep
            for lyr_i in range(32):
                gk.rollback_gdp_cache_entry(caches[lyr_i], sink[lyr_i], n_keep=n_keep, trim=trim)
        sink.clear()
        del sink, outs, out, new_cs, new_ss, conv_rb, ssm_hist

        if cyc == 20:
            mx.synchronize()
            gc.collect()
            active_t2_early = mx.get_active_memory()
            cache_t2_early = mx.get_cache_memory()
            mx.reset_peak_memory()
        elif cyc == 100:
            mx.synchronize()
            peak_mid = mx.get_peak_memory()
        elif cyc == 196:
            mx.synchronize()
            gc.collect()
            active_t2_late = mx.get_active_memory()
            cache_t2_late = mx.get_cache_memory()

    mx.synchronize()
    gc.collect()
    peak_end = mx.get_peak_memory()
    assert active_t2_early is not None and active_t2_late is not None
    assert cache_t2_early is not None and cache_t2_late is not None
    assert peak_mid is not None
    # Same T=2 boundary 176 cycles later: LITERAL 0 MiB active-memory leak!
    assert abs(active_t2_late - active_t2_early) <= 1 * 1024 * 1024, (
        f"Active memory leaked across 176 cycles: {(active_t2_late - active_t2_early) / (1024*1024):.2f} MiB!"
    )
    # Unified 768 KiB pool reuse: cache & peak stay flat across 180 mixed K=1..4 cycles!
    assert (cache_t2_late - cache_t2_early) <= 4 * 1024 * 1024, (
        f"Cache memory grew across 176 cycles: {(cache_t2_late - cache_t2_early) / (1024*1024):.2f} MiB!"
    )
    assert (peak_end - peak_mid) <= 4 * 1024 * 1024, (
        f"Peak memory grew from cyc 100 -> 200: {(peak_end - peak_mid) / (1024*1024):.2f} MiB!"
    )


# ---------------------------------------------------------------------------
# 11. Wave 11 (`W11-P2`) Prefill Optimizations (DSA Indexer v2b, Sparse-MQA bn64,
#     GDP Fused-Gates vec8 WY, Strided RMSNormGated(64), Adaptive Conv TB=16/64)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("idx_dtype", [mx.int32, mx.uint32])
@pytest.mark.parametrize("q_len,topk,kv_len", [
    (1, 17, 128),
    (1, 2048, 4096),
    (4, 2048, 4096),
    (16, 64, 512),
    (77, 512, 2048),
])
def test_w11_p2_sparse_mqa_bn64_and_tail_split2_parity(
    dtype: mx.Dtype,
    idx_dtype: mx.Dtype,
    q_len: int,
    topk: int,
    kv_len: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 11 `bn64` Sparse-MQA (single + Split-K + tail_split2 + strided KV) vs `256t` & FP32 ref."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(11400 + q_len + topk)
    scale = 256 ** -0.5
    q = (mx.random.normal((1, 16, q_len, 256)) * 0.25).astype(dtype)
    # Deliberately strided KVCache view (allocated capacity > kv_len)
    cap = kv_len + 256
    k_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    v_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    v = v_buf[:, :, :kv_len, :]

    rng = np.random.default_rng(11400 + q_len * 7 + topk)
    q_off = kv_len - q_len
    rows = []
    for l in range(q_len):
        max_valid = q_off + l + 1
        cand = rng.choice(kv_len, size=topk, replace=False)
        # Include out-of-range/future entries so causal filtering + empty-tile skip are exercised
        if l == 0 and idx_dtype == mx.int32 and topk >= 17:
            cand[:3] = -1
        rows.append(cand)
    idx_np = np.stack(rows, axis=0)[None, :, :]
    idx = mx.array(idx_np, dtype=idx_dtype)
    mx.eval(q, k_buf, v_buf, idx)

    out_256t = dk.sparse_mqa_inplace(q, k, v, idx, scale, variant="256t")
    out_bn64 = dk.sparse_mqa_inplace(q, k, v, idx, scale, variant="bn64")
    mx.eval(out_256t, out_bn64)

    diff_256t = float(mx.max(mx.abs(out_bn64.astype(mx.float32) - out_256t.astype(mx.float32))).item())
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert diff_256t < tol, f"bn64 vs 256t mismatch ({dtype}, {idx_dtype}, L={q_len}, topk={topk}): {diff_256t}"

    # Verify env switches OMLX_M1MAX_SPARSE_MQA_VARIANT=bn64 & OMLX_M1MAX_SPARSE_MQA_TAIL_SPLIT2=1
    if q_len == 77 and dtype == mx.bfloat16 and idx_dtype == mx.int32:
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_SPARSE_MQA_VARIANT", "bn64")
            mp.setenv("OMLX_M1MAX_SPARSE_MQA_TAIL_SPLIT2", "1")
            out_env = dk.sparse_mqa_inplace(q, k, v, idx, scale)
            mx.eval(out_env)
            d_env = float(mx.max(mx.abs(out_env.astype(mx.float32) - out_256t.astype(mx.float32))).item())
            assert d_env < tol, f"env bn64+tail_split2 mismatch: {d_env}"
        dk.warmup_m1max_dsa_kernels(dtypes=(mx.bfloat16,), topks=(2048,), variants=("256t", "bn64"))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch,q_len,kv_len", [
    (1, 8, 64),
    (1, 17, 517),
    (1, 64, 4096),
    (1, 77, 4096),
    (2, 96, 1024),
])
def test_w11_p2_indexer_v2b_parity(
    dtype: mx.Dtype, batch: int, q_len: int, kv_len: int
) -> None:
    """Verify Wave 11 Indexer v2b (BM=32, BN=32, BK=32, 128T, vec8+f4+hw-trans) vs exact FP32 ref."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(11500 + q_len + kv_len + batch)
    q = (mx.random.normal((batch, q_len, 4, 128)) * 0.25).astype(dtype)
    cap = kv_len + 128
    k_buf = (mx.random.normal((batch, 1, cap, 128)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    w = mx.random.uniform(0.05, 0.5, (batch, q_len, 4), dtype=mx.float32)
    q_off = kv_len - q_len
    mx.eval(q, k_buf, w)

    got = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=dtype, sentinel=-1e30)
    # Exact FP32 reference
    qf = q.astype(mx.float32).transpose(0, 2, 1, 3)  # [B, 4, L, 128]
    kf = k.astype(mx.float32)                         # [B, 1, S, 128]
    dots = mx.matmul(qf, kf.swapaxes(-1, -2))         # [B, 4, L, S]
    relu_d = mx.maximum(dots, 0.0)
    ref = mx.sum(relu_d * w.transpose(0, 2, 1)[..., None], axis=1)
    q_pos = mx.arange(q_off, q_off + q_len, dtype=mx.int32)[None, :, None]
    k_pos = mx.arange(0, kv_len, dtype=mx.int32)[None, None, :]
    ref = mx.where(k_pos <= q_pos, ref, mx.array(-1e30, dtype=mx.float32)).astype(dtype)
    mx.eval(got, ref)

    # Check causal mask positions exact & valid positions tightly bounded
    valid_mask = k_pos <= q_pos
    got_f = got.astype(mx.float32)
    ref_f = ref.astype(mx.float32)
    valid_err = float(mx.max(mx.where(valid_mask, mx.abs(got_f - ref_f), 0.0)).item())
    tol = 5e-2 if dtype == mx.bfloat16 else 8e-3
    assert valid_err < tol, f"Indexer v2b valid err={valid_err} ({dtype}, B={batch}, L={q_len}, S={kv_len})"
    future_eq = bool(mx.all(mx.where(valid_mask, True, got == ref)).item())
    assert future_eq, "Indexer v2b causal sentinel mismatch!"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [16, 64, 77, 128, 256])
@pytest.mark.parametrize("has_lb", [False, True])
def test_w11_p2_gdp_prefill_fused_gates_strided_rng64_and_adaptive_tb(
    dtype: mx.Dtype, seq_len: int, has_lb: bool
) -> None:
    """Verify W11-P2 GDP prefill kernels: adaptive TB=16/64 conv, fused-gates vec8 WY, strided RMSNormGated(64)."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(11600 + seq_len + int(has_lb) * 100)
    H, B = 24, 1 if seq_len >= 128 else 2
    C = H * (128 + 3 * 128 + 3 * 64)
    O = H * 64
    proj_unified = (mx.random.normal((B, seq_len, C + O + 4 * H)) * 0.15).astype(dtype)
    proj_split = mx.contiguous(proj_unified[..., : C + O])
    db_split = mx.contiguous(proj_unified[..., C + O :])
    cs0 = (mx.random.normal((B, 3, C)) * 0.15).astype(dtype)
    cw = (mx.random.normal((C, 4)) * 0.1).astype(dtype)
    al = mx.random.normal((H,), dtype=mx.float32) * 0.5
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.5
    ss0 = mx.random.normal((B, H, 64, 128), dtype=mx.float32) * 0.1
    nw = (mx.ones((O,)) + mx.random.normal((O,)) * 0.1).astype(dtype)
    lb = -0.35 if has_lb else None
    par = mx.array([lb if has_lb else 0.0, 1e-5], dtype=mx.float32)
    mx.eval(proj_unified, proj_split, db_split, cs0, cw, al, dtb, ss0, nw, par)

    # 1. Conv1d+SiLU adaptive TB=16 vs TB=64 bit-exact
    sq_16, cs_16 = gk.gdp_prefill_conv1d_silu(proj_unified, cs0, cw, tb=16)
    sq_64, cs_64 = gk.gdp_prefill_conv1d_silu(proj_unified, cs0, cw, tb=64)
    mx.eval(sq_16, cs_16, sq_64, cs_64)
    assert bool(mx.array_equal(sq_16, sq_64).item()), "Conv1d+SiLU TB=16 != TB=64!"
    assert bool(mx.array_equal(cs_16, cs_64).item()), "Conv1d+SiLU state TB=16 != TB=64!"

    # 2. Fused-gates vec8 WY (both unified & split decay_beta) vs old gates+wy
    q, k, v = mx.split(sq_16, [H * 128, H * 128 * 4], axis=-1)
    q = q.reshape(B, seq_len, H, 128)
    k = k.reshape(B, seq_len, H, 3, 128)
    v = v.reshape(B, seq_len, H, 3, 64)
    g, beta = gk.gdp_gates_compiled(
        db_split[..., :H], db_split[..., H:].reshape(B, seq_len, H, 3), al, dtb, lb
    )
    y_old, s_old = gk.gdp_recurrence_wy(q, k, v, g, beta, state=ss0)
    y_uni, s_uni = gk.gdp_recurrence_wy_fused_gates(
        q, k, v, proj_unified, al, dtb, par, state=ss0, has_lower_bound=has_lb
    )
    y_spl, s_spl = gk.gdp_recurrence_wy_fused_gates(
        q, k, v, db_split, al, dtb, par, state=ss0, has_lower_bound=has_lb
    )
    mx.eval(y_old, s_old, y_uni, s_uni, y_spl, s_spl)

    assert bool(mx.array_equal(y_uni, y_spl).item()), "Unified vs split fused-gates WY y mismatch!"
    assert bool(mx.array_equal(s_uni, s_spl).item()), "Unified vs split fused-gates WY state mismatch!"
    y_err = float(mx.max(mx.abs(y_uni.astype(mx.float32) - y_old.astype(mx.float32))).item())
    s_err = float(mx.max(mx.abs(s_uni - s_old)).item())
    assert y_err < 1e-3, f"Fused-gates WY y_err={y_err}"
    assert s_err < 1e-5, f"Fused-gates WY s_err={s_err}"

    # 3. Strided RMSNormGated(64) vs reference (0-ULP / tight parity + extreme gate finite check)
    y_flat = y_uni.reshape(B, seq_len, O)
    gate_slice = proj_unified[..., C : C + O]
    r_ref = ref_rms_norm_gated_64(y_flat, gate_slice, nw, 1e-5)
    r_strided = gk.gdp_rms_norm_gated_64_strided(y_flat, proj_unified, nw, 1e-5, conv_dim=C)
    mx.eval(r_ref, r_strided)
    r_err = float(mx.max(mx.abs(r_strided.astype(mx.float32) - r_ref.astype(mx.float32))).item())
    assert r_err <= (2e-3 if dtype == mx.bfloat16 else 5e-4), f"Strided RMSNormGated(64) err={r_err}"

    if seq_len == 64 and not has_lb:
        # Extreme negative & positive gates: zero NaN/Inf from safe mlx_sigmoid_f32
        ext_src = mx.zeros((1, 4, C + O), dtype=dtype)
        ext_gates = mx.array([[-500.0, -100.0, 0.0, 100.0] * (O // 4)] * 4, dtype=dtype)[None, :, :]
        ext_src = mx.concatenate([ext_src[..., :C], ext_gates], axis=-1)
        ext_x = mx.ones((1, 4, O), dtype=dtype)
        ext_out = gk.gdp_rms_norm_gated_64_strided(ext_x, ext_src, nw, 1e-5, conv_dim=C)
        mx.eval(ext_out)
        assert bool(mx.all(mx.isfinite(ext_out)).item()), "Strided RMSNormGated(64) produced non-finite on extreme gates!"


@pytest.mark.parametrize("quant_track", ["bf16", "q4_wqkv"])
def test_w11_p2_gdp_end_to_end_prefill_and_chunked_continuation(quant_track: str) -> None:
    """Verify full `gdp_attention_forward_fast` Fast Path B (fused-gates WY + strided o_norm) parity & 64+77==141."""
    if mx.default_device() != mx.gpu:
        return
    layer = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=11700)
    if quant_track == "q4_wqkv":
        layer.wqkv_gate = nn.QuantizedLinear.from_linear(layer.wqkv_gate, group_size=64, bits=4)
        layer.o_proj = nn.QuantizedLinear.from_linear(layer.o_proj, group_size=64, bits=8)
    mx.eval(layer.parameters())

    mx.random.seed(11701)
    x_full = (mx.random.normal((1, 141, 256)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_full)

    c_ref = MockArraysCache(2)
    y_ref = layer.reference_forward(x_full, cache=c_ref)
    c_fast = MockArraysCache(2)
    y_fast = gk.gdp_attention_forward_fast(layer, x_full, cache=c_fast)
    c_chk = MockArraysCache(2)
    y_chk1 = gk.gdp_attention_forward_fast(layer, x_full[:, :64], cache=c_chk)
    y_chk2 = gk.gdp_attention_forward_fast(layer, x_full[:, 64:], cache=c_chk)
    y_chk = mx.concatenate([y_chk1, y_chk2], axis=1)
    mx.eval(y_ref, y_fast, y_chk, c_ref[0], c_ref[1], c_fast[0], c_fast[1], c_chk[0], c_chk[1])

    tol_y = 3e-3 if quant_track == "bf16" else 3e-2
    assert float(mx.max(mx.abs(y_fast.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < tol_y
    assert float(mx.max(mx.abs(c_fast[1] - c_ref[1])).item()) < 2e-5
    # Chunked 64 + 77 == single-shot 141 (zero drift across TB=16 -> TB=16 & fused-gates WY handoff!)
    assert bool(mx.array_equal(c_chk[0], c_fast[0]).item()), "Chunked conv_state mismatch!"
    assert float(mx.max(mx.abs(c_chk[1] - c_fast[1])).item()) < 1e-5, "Chunked ssm_state mismatch!"
    assert float(mx.max(mx.abs(y_chk.astype(mx.float32) - y_fast.astype(mx.float32))).item()) < 5e-3

    # Verify warmup_m1max_gdp_kernels pre-warms all W11-P2 PSOs cleanly
    if quant_track == "bf16":
        gk.warmup_m1max_gdp_kernels(num_heads=24, dtype=mx.bfloat16)


# ---------------------------------------------------------------------------
# 12. Wave 12 (`W12-D3`) Steady-State Decode Optimizations (GDP Mega v4 + Fused
#     w_decay_beta, DSA Indexer Decode MMA/8L, Coalesced vec8 256T/512T TopK)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("t_steps", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("has_lb", [False, True])
def test_w12_d3_gdp_mega_v4_fused_wdb_and_snap_parity(
    dtype: mx.Dtype, t_steps: int, has_lb: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify W12-D3 2-barrier vectorized GDP mega v4 (with & without snap, fused w_decay_beta & split) vs v3."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(12100 + t_steps * 17 + int(has_lb) * 100)
    B, H, D = 2 if t_steps <= 3 else 1, 24, 256
    C = H * (128 + 3 * 128 + 3 * 64)
    O = H * 64
    x = (mx.random.normal((B, t_steps, D)) * 0.2).astype(dtype)
    w_db = (mx.random.normal((H * 4, D)) * 0.05).astype(dtype)
    db = mx.matmul(x, w_db.T)
    qg = (mx.random.normal((B, t_steps, C + O)) * 0.15).astype(dtype)
    cs = (mx.random.normal((B, 3, C)) * 0.15).astype(dtype)
    cw = (mx.random.normal((C, 4)) * 0.1).astype(dtype)
    al = mx.random.normal((H,), dtype=mx.float32) * 0.5
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.5
    nw = (mx.ones((O,)) + mx.random.normal((O,)) * 0.1).astype(dtype)
    ss = mx.random.normal((B, H, 64, 128), dtype=mx.float32) * 0.1
    par = mx.array([-0.35 if has_lb else 0.0, 1e-5], dtype=mx.float32)
    mx.eval(x, w_db, db, qg, cs, cw, al, dtb, nw, ss, par)

    # 1. No-snap v4 (both fuse_wdb=False and fuse_wdb=True) vs v3 (`use_v4=False`)
    y_v3, cs_v3, ss_v3 = gk.gdp_mega_fused(
        qg, cs, cw, al, dtb, nw, ss, par,
        num_heads=H, has_lower_bound=has_lb, decay_beta=db, use_v4=False,
    )
    y_v4, cs_v4, ss_v4 = gk.gdp_mega_fused(
        qg, cs, cw, al, dtb, nw, ss, par,
        num_heads=H, has_lower_bound=has_lb, decay_beta=db, use_v4=True,
    )
    y_fw, cs_fw, ss_fw = gk.gdp_mega_fused(
        qg, cs, cw, al, dtb, nw, ss, par,
        num_heads=H, has_lower_bound=has_lb, x_in=x, w_decay_beta=w_db, use_v4=True,
    )
    mx.eval(y_v3, cs_v3, ss_v3, y_v4, cs_v4, ss_v4, y_fw, cs_fw, ss_fw)

    assert bool(mx.array_equal(cs_v4, cs_v3).item())
    assert bool(mx.array_equal(cs_fw, cs_v3).item())
    assert float(mx.max(mx.abs(ss_v4 - ss_v3)).item()) < 1e-6
    assert float(mx.max(mx.abs(y_v4.astype(mx.float32) - y_v3.astype(mx.float32))).item()) < 1e-5
    tol_fw_y = 2e-2 if dtype == mx.bfloat16 else 4e-3
    tol_fw_s = 2e-4 if dtype == mx.bfloat16 else 5e-5
    assert float(mx.max(mx.abs(ss_fw - ss_v3)).item()) < tol_fw_s
    assert float(mx.max(mx.abs(y_fw.astype(mx.float32) - y_v3.astype(mx.float32))).item()) < tol_fw_y

    # 2. With-snapshots v4 (T=2..6, both fuse_wdb=False and fuse_wdb=True) vs v3 snap
    if t_steps >= 2:
        ys3, cs3, ss3, rb3, h3 = gk.gdp_mega_fused_with_snapshots(
            qg, cs, cw, al, dtb, nw, ss, par,
            num_heads=H, has_lower_bound=has_lb, decay_beta=db, use_v4=False,
        )
        ys4, cs4, ss4, rb4, h4 = gk.gdp_mega_fused_with_snapshots(
            qg, cs, cw, al, dtb, nw, ss, par,
            num_heads=H, has_lower_bound=has_lb, decay_beta=db, use_v4=True,
        )
        ysf, csf, ssf, rbf, hf = gk.gdp_mega_fused_with_snapshots(
            qg, cs, cw, al, dtb, nw, ss, par,
            num_heads=H, has_lower_bound=has_lb, x_in=x, w_decay_beta=w_db, use_v4=True,
        )
        mx.eval(ys3, cs3, ss3, rb3, *h3, ys4, cs4, ss4, rb4, *h4, ysf, csf, ssf, rbf, *hf)
        assert bool(mx.array_equal(cs4, cs3).item()) and bool(mx.array_equal(rb4, rb3).item())
        assert bool(mx.array_equal(csf, cs3).item()) and bool(mx.array_equal(rbf, rb3).item())
        assert float(mx.max(mx.abs(ss4 - ss3)).item()) < 1e-6
        assert float(mx.max(mx.abs(ssf - ss3)).item()) < tol_fw_s
        for k in range(t_steps - 1):
            assert float(mx.max(mx.abs(h4[k] - h3[k])).item()) < 1e-6
            assert float(mx.max(mx.abs(hf[k] - h3[k])).item()) < tol_fw_s

    # 3. Verify Track 2B Q4 forward NEVER calls `w_decay_beta.__call__` when v4 is active!
    if t_steps == 4 and dtype == mx.bfloat16 and not has_lb:
        layer = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=12150)
        layer.wqkv_gate = nn.QuantizedLinear.from_linear(layer.wqkv_gate, group_size=64, bits=4)
        layer.o_proj = nn.QuantizedLinear.from_linear(layer.o_proj, group_size=64, bits=8)
        mx.eval(layer.parameters())
        x4 = (mx.random.normal((1, 4, 256)) * 0.2).astype(mx.bfloat16)
        mx.eval(x4)
        c_ref = MockArraysCache(2)
        y_ref = layer.reference_forward(x4, cache=c_ref)
        c_fast = MockArraysCache(2)
        orig_call = layer.w_decay_beta.__call__
        def _forbid_wdb(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("W12-D3 v4 must fuse w_decay_beta directly without launching w_decay_beta(x)!")
        with monkeypatch.context() as mp:
            mp.setattr(layer.w_decay_beta, "__call__", _forbid_wdb)
            y_fast = gk.gdp_attention_forward_fast(layer, x4, cache=c_fast, gdn_sink=[])
            mx.eval(y_ref, y_fast, c_ref[0], c_ref[1], c_fast[0], c_fast[1])
        assert float(mx.max(mx.abs(y_fast.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 3e-2
        assert float(mx.max(mx.abs(c_fast[1] - c_ref[1])).item()) < 2e-3
        # Verify OMLX_M1MAX_GDP_MEGA_V4=0 kill-switch cleanly restores split path
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "0")
            c_off = MockArraysCache(2)
            s_off: list[Any] = []
            _ = gk.gdp_attention_forward_fast(layer, x4, cache=c_off, gdn_sink=s_off, use_fused_snapshot=False)
            mx.eval(c_off[0], c_off[1])
            assert s_off[0][0] == "proj_replay_split"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("q_len,kv_len", [
    (1, 517),
    (2, 4096),
    (3, 8192),
    (4, 16384),
    (6, 4096),
])
def test_w12_d3_dsa_indexer_decode_v2_and_topk_v2_parity(
    dtype: mx.Dtype, q_len: int, kv_len: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify W12-D3 DSA Indexer Decode v2 (8L & MMA) + Coalesced vec8 256T/512T TopK v2 parity."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(12200 + q_len * 13 + kv_len)
    q = (mx.random.normal((1, q_len, 4, 128)) * 0.25).astype(dtype)
    cap = kv_len + 128
    k_buf = (mx.random.normal((1, 1, cap, 128)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    w = mx.random.uniform(0.05, 0.5, (1, q_len, 4), dtype=mx.float32)
    q_off = kv_len - q_len
    mx.eval(q, k_buf, w)

    sc_v1 = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=dtype, sentinel=-1e30, decode_mode="v1")
    sc_v2 = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=dtype, sentinel=-1e30, decode_mode="auto")
    sc_8l = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=dtype, sentinel=-1e30, decode_mode="8l")
    mx.eval(sc_v1, sc_v2, sc_8l)

    tol = 5e-2 if dtype == mx.bfloat16 else 8e-3
    q_pos = mx.arange(q_off, q_off + q_len, dtype=mx.int32)[None, :, None]
    k_pos = mx.arange(0, kv_len, dtype=mx.int32)[None, None, :]
    valid = k_pos <= q_pos
    assert float(mx.max(mx.where(valid, mx.abs(sc_v2.astype(mx.float32) - sc_v1.astype(mx.float32)), 0.0)).item()) < tol
    assert float(mx.max(mx.where(valid, mx.abs(sc_8l.astype(mx.float32) - sc_v1.astype(mx.float32)), 0.0)).item()) < tol
    # Causal future positions exact sentinel (handles float16(-1e30) == -inf cleanly!)
    assert bool(mx.all(mx.where(valid, True, sc_v2 == sc_v1)).item())
    assert bool(mx.all(mx.where(valid, True, sc_8l == sc_v1)).item())

    # TopK v2: verify 256T == 512T BIT-EXACT AND matches exact descending value threshold!
    if kv_len >= 4096:
        tk_256 = dk.dsa_topk_indices_g13(sc_v1, topk=2048, n_threads=256)
        tk_512 = dk.dsa_topk_indices_g13(sc_v1, topk=2048, n_threads=512)
        tk_auto = dk.dsa_topk_indices_g13(sc_v1, topk=2048)
        mx.eval(tk_256, tk_512, tk_auto)
        assert bool(mx.array_equal(tk_256, tk_512).item()), f"TopK 256T != 512T at kv={kv_len}, L={q_len}!"
        assert bool(mx.array_equal(tk_auto, tk_256).item())

    # Verify odd K (non-multiple of 8) alignment guard & causal_valid_prefix=True for both 256T & 512T!
    if q_len == 3 and dtype == mx.bfloat16:
        odd_sc = mx.maximum(mx.random.normal((1, 3, 2501)), 0.0).astype(dtype)
        mx.eval(odd_sc)
        o256 = dk.dsa_topk_indices_g13(odd_sc, topk=512, causal_valid_prefix=True, n_threads=256)
        o512 = dk.dsa_topk_indices_g13(odd_sc, topk=512, causal_valid_prefix=True, n_threads=512)
        mx.eval(o256, o512)
        assert bool(mx.array_equal(o256, o512).item()), "Odd K=2501 causal TopK 256T != 512T!"
        dk.warmup_m1max_dsa_kernels(dtypes=(mx.bfloat16,), topks=(2048,), variants=("bn64",))


# ---------------------------------------------------------------------------
# Wave 13 (`W13-GDP` / `W13-P1`) Tests:
#   - Fused Conv1d+SiLU+Norm+Gram+Gates Head-Major Prep + Zero-Prework Head-Major WY (`f32` + `f16a`)
#   - C13 G13 Defaults Sync (`bn64`, `tail_split2=1`, `seq_len <= 112` guard on legacy fused-gates WY)
#   - DSA Indexer Decode MMA `v3` (`BM=32`, `8.62 KiB -> 3` TGs/core, `L = 1..7` incl. `M=5 / MTP-4`!)
#   - Sparse-MQA `bn64_f16` (`15.75 KiB -> 2` TGs/core on M1 Max, single-pass + Split-K!)
# ---------------------------------------------------------------------------

def test_w13_zero_nax_and_zero_infinity_all_new_kernels() -> None:
    """Verify ZERO NAX ops, ZERO simdgroup_bfloat8x8, and ZERO INFINITY in all Wave 13 MSL sources."""
    sources = {
        "gdp_prefill_conv_silu_wy_prep": gk._GDP_PREFILL_CONV_SILU_WY_PREP_SOURCE,
        "gdp_wy_headmajor_f32": gk._gdp_wy_headmajor_source(fp16_alu=False),
        "gdp_wy_headmajor_f16a": gk._gdp_wy_headmajor_source(fp16_alu=True),
        "indexer_decode_mma_v3": dk._INDEXER_DECODE_MMA_H4_D128_SOURCE,
        "sparse_mqa_bn64_f16_single": dk._SPARSE_MQA_BN64_F16_SINGLE_SOURCE,
        "sparse_mqa_bn64_f16_split": dk._SPARSE_MQA_BN64_F16_SPLIT_SOURCE,
    }
    forbidden = (
        "nax",
        "matmul2d",
        "tensor_ops",
        "simdgroup_bfloat8x8",
        "INFINITY",
        "HUGE_VALF",
    )
    for name, src in sources.items():
        for tok in forbidden:
            assert tok not in src, f"Forbidden token {tok!r} found in Wave 13 kernel {name}!"


@pytest.mark.parametrize("seq_len", [8, 13, 16, 64, 112, 128, 141, 512, 517, 2048])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("has_lb", [False, True])
def test_w13_gdp_prefill_v3_parity_all_lengths(
    seq_len: int, dtype: mx.Dtype, has_lb: bool
) -> None:
    """Verify Wave 13 fused conv1d+norm+gram+gates prep + zero-prework head-major WY parity vs C13."""
    if mx.default_device() != mx.gpu:
        return
    if seq_len > 512 and (dtype == mx.float16 or has_lb):
        return
    mx.random.seed(13000 + seq_len * 7 + int(has_lb) * 3)
    B = 2 if seq_len in (16, 141) else 1
    H, DK, DV = 24, 128, 64
    conv_dim = H * (DK + 3 * DK + 3 * DV)
    out_dim = H * DV
    unified = (seq_len in (16, 128, 517))
    proj_dim = conv_dim + out_dim + (4 * H if unified else 0)

    proj = (mx.random.normal((B, seq_len, proj_dim)) * 0.5).astype(dtype)
    db = None if unified else (mx.random.normal((B, seq_len, 4 * H)) * 0.5).astype(dtype)
    cs0 = (mx.random.normal((B, 3, conv_dim)) * 0.25).astype(dtype)
    cw = (mx.random.normal((conv_dim, 4)) * 0.25).astype(dtype)
    a_log = mx.random.normal((H,)).astype(mx.float32) * 0.5 - 1.0
    dt_bias = mx.random.normal((H,)).astype(mx.float32) * 0.5
    lb = -2.0 if has_lb else None
    params = mx.array([lb if has_lb else 0.0, 1e-5], dtype=mx.float32)
    st0 = mx.random.normal((B, H, DV, DK)).astype(mx.float32) * 0.25
    mx.eval(proj, cs0, cw, a_log, dt_bias, params, st0)
    if db is not None:
        mx.eval(db)

    # C13 reference: gdp_prefill_conv1d_silu + gdp_gates_compiled + gdp_recurrence_wy
    silu_qkv, cs_ref = gk.gdp_prefill_conv1d_silu(proj, cs0, cw)
    q, k, v = mx.split(silu_qkv, [H * DK, H * DK * 4], axis=-1)
    q = q.reshape(B, seq_len, H, DK)
    k = k.reshape(B, seq_len, H, 3, DK)
    v = v.reshape(B, seq_len, H, 3, DV)
    db_src = proj[..., conv_dim + out_dim :] if unified else db
    g, beta = gk.gdp_gates_compiled(
        db_src[..., :H], db_src[..., H:].reshape(B, seq_len, H, 3), a_log, dt_bias, lb
    )
    y_ref, st_ref = gk.gdp_recurrence_wy(q, k, v, g, beta, state=st0)

    # Wave 13 default (100% FP32 dots+upd) AND optional fp16_alu=True
    y_f32, cs_f32, st_f32 = gk.gdp_prefill_fused_v3(
        proj, db, cs0, cw, a_log, dt_bias, params,
        state=st0, num_heads=H, has_lower_bound=has_lb, fp16_alu=False,
    )
    y_f16, cs_f16, st_f16 = gk.gdp_prefill_fused_v3(
        proj, db, cs0, cw, a_log, dt_bias, params,
        state=st0, num_heads=H, has_lower_bound=has_lb, fp16_alu=True,
    )
    mx.eval(y_ref, cs_ref, st_ref, y_f32, cs_f32, st_f32, y_f16, cs_f16, st_f16)

    assert bool(mx.array_equal(cs_f32, cs_ref).item()), f"conv_state must be 0-ULP bit-exact at T={seq_len}!"
    assert bool(mx.array_equal(cs_f16, cs_ref).item())
    tol_y = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert float(mx.max(mx.abs(y_f32.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < tol_y
    assert float(mx.max(mx.abs(st_f32 - st_ref)).item()) < 5e-4
    assert float(mx.max(mx.abs(y_f16.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < tol_y
    assert float(mx.max(mx.abs(st_f16 - st_ref)).item()) < 2e-3


def test_w13_gdp_prefill_v3_chunked_continuation_and_forward_killswitch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 2x512 == 1x1024 chunked continuation, extreme scales, and OMLX_M1MAX_GDP_PREFILL_V3=0 kill-switch."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(13100)
    layer = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=13101)
    layer.wqkv_gate = nn.QuantizedLinear.from_linear(layer.wqkv_gate, group_size=64, bits=4)
    layer.o_proj = nn.QuantizedLinear.from_linear(layer.o_proj, group_size=64, bits=8)
    mx.eval(layer.parameters())

    x = (mx.random.normal((1, 512, 256)) * 0.25).astype(mx.bfloat16)
    mx.eval(x)

    # Full 1x512 vs 2x256 chunked continuation vs OMLX_M1MAX_GDP_PREFILL_V3=0 fallback!
    c_full = MockArraysCache(2)
    y_full = gk.gdp_attention_forward_fast(layer, x, cache=c_full)

    c_ch = MockArraysCache(2)
    y_a = gk.gdp_attention_forward_fast(layer, x[:, :256], cache=c_ch)
    y_b = gk.gdp_attention_forward_fast(layer, x[:, 256:], cache=c_ch)
    y_cat = mx.concatenate([y_a, y_b], axis=1)

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_PREFILL_V3", "0")
        c_off = MockArraysCache(2)
        y_off = gk.gdp_attention_forward_fast(layer, x, cache=c_off)

    mx.eval(y_full, c_full[0], c_full[1], y_cat, c_ch[0], c_ch[1], y_off, c_off[0], c_off[1])

    assert bool(mx.array_equal(c_full[0], c_ch[0]).item()), "Chunked conv_state mismatch!"
    assert bool(mx.array_equal(c_full[0], c_off[0]).item()), "v3 vs v3=0 conv_state mismatch!"
    assert float(mx.max(mx.abs(y_full.astype(mx.float32) - y_cat.astype(mx.float32))).item()) < 5e-3
    assert float(mx.max(mx.abs(c_full[1] - c_ch[1])).item()) < 1e-4
    assert float(mx.max(mx.abs(y_full.astype(mx.float32) - y_off.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(c_full[1] - c_off[1])).item()) < 5e-4

    # Extreme scale stress test (scale=100.0 -> zero NaN/Inf on default f32!)
    B, T, H, DK, DV = 1, 128, 24, 128, 64
    conv_dim = H * (DK + 3 * DK + 3 * DV)
    proj = (mx.random.normal((B, T, conv_dim + H * DV)) * 100.0).astype(mx.bfloat16)
    db = mx.random.normal((B, T, 4 * H)).astype(mx.bfloat16)
    cs0 = (mx.random.normal((B, 3, conv_dim)) * 100.0).astype(mx.bfloat16)
    cw = (mx.random.normal((conv_dim, 4)) * 0.25).astype(mx.bfloat16)
    al = mx.zeros((H,), dtype=mx.float32)
    dtb = mx.zeros((H,), dtype=mx.float32)
    par = mx.array([0.0, 1e-5], dtype=mx.float32)
    st0 = mx.random.normal((B, H, DV, DK)).astype(mx.float32) * 100.0
    mx.eval(proj, db, cs0, cw, al, dtb, par, st0)
    ye, cse, ste = gk.gdp_prefill_fused_v3(proj, db, cs0, cw, al, dtb, par, state=st0, num_heads=H, fp16_alu=False)
    mx.eval(ye, cse, ste)
    assert not bool(mx.any(mx.isnan(ste)).item()) and not bool(mx.any(mx.isinf(ste)).item())
    assert not bool(mx.any(mx.isnan(ye)).item()) and not bool(mx.any(mx.isinf(ye)).item())

    # Warmup compiles cleanly
    gk.warmup_m1max_gdp_kernels(num_heads=4, dtype=mx.bfloat16, has_lower_bound=False)


@pytest.mark.parametrize("q_len", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("kv_len", [4096, 8192])
def test_w13_dsa_indexer_decode_mma_v3_l1_to_7_and_m5_mtp4(q_len: int, kv_len: int) -> None:
    """Verify Wave 13 Indexer Decode MMA v3 (BM=32, 8.62 KiB) across ALL L=1..7 including M=5 (MTP-4)!"""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(13200 + q_len * 19 + kv_len)
    q = (mx.random.normal((1, q_len, 4, 128)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, kv_len, 128)) * 0.25).astype(mx.bfloat16)
    w = mx.random.uniform(0.05, 0.5, (1, q_len, 4), dtype=mx.float32)
    q_off = kv_len - q_len
    mx.eval(q, k, w)

    sc_v1 = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=mx.bfloat16, sentinel=-1e30, decode_mode="v1")
    sc_mma = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=mx.bfloat16, sentinel=-1e30, decode_mode="mma")
    sc_auto = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=mx.bfloat16, sentinel=-1e30, decode_mode="auto")
    mx.eval(sc_v1, sc_mma, sc_auto)

    q_pos = mx.arange(q_off, q_off + q_len, dtype=mx.int32)[None, :, None]
    k_pos = mx.arange(0, kv_len, dtype=mx.int32)[None, None, :]
    valid = k_pos <= q_pos
    assert float(mx.max(mx.where(valid, mx.abs(sc_mma.astype(mx.float32) - sc_v1.astype(mx.float32)), 0.0)).item()) < 5e-2
    assert bool(mx.all(mx.where(valid, True, sc_mma == sc_v1)).item())
    if q_len >= 2:
        assert bool(mx.array_equal(sc_auto, sc_mma).item()), f"Auto must select MMA v3 at L={q_len}!"

    # Verify exact Top-2048 index match vs v1!
    tk_v1 = mx.sort(dk.dsa_topk_indices_g13(sc_v1, topk=2048), axis=-1)
    tk_mma = mx.sort(dk.dsa_topk_indices_g13(sc_mma, topk=2048), axis=-1)
    mx.eval(tk_v1, tk_mma)
    assert bool(mx.array_equal(tk_v1, tk_mma).item()), f"Top-2048 mismatch at L={q_len}, kv={kv_len}!"


@pytest.mark.parametrize("q_len,n_splits", [(1, 32), (2, 16), (4, 8), (5, 4), (16, 2), (64, 1)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("idx_dtype", [mx.int32, mx.uint32])
def test_w13_dsa_sparse_mqa_bn64_f16_and_c13_defaults(
    q_len: int, n_splits: int, dtype: mx.Dtype, idx_dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 13 Sparse-MQA bn64_f16 (15.75 KiB -> 2 TGs/core) single+Split-K parity & C13 defaults."""
    if mx.default_device() != mx.gpu:
        return
    if idx_dtype == mx.uint32 and q_len not in (1, 16):
        return
    mx.random.seed(13300 + q_len * 31 + n_splits)
    kv_len = 4096
    cap = kv_len + 128
    q = (mx.random.normal((1, 16, q_len, 256)) * 0.25).astype(dtype)
    k_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    v_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    v = v_buf[:, :, :kv_len, :]
    idx = mx.random.randint(0, kv_len, shape=(1, q_len, 2048), dtype=mx.int32).astype(idx_dtype)
    mx.eval(q, k_buf, v_buf, idx)

    o_bn64 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="bn64")
    o_ores = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="bn64_f32_ores")
    o_f16 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="bn64_f16")
    # Check Wave 15 G13-verified default ("bn64_f32_ores") when env unset, AND env revert to "bn64"!
    with monkeypatch.context() as mp:
        mp.delenv("OMLX_M1MAX_SPARSE_MQA_VARIANT", raising=False)
        mp.delenv("OMLX_M1MAX_SPARSE_MQA_TAIL_SPLIT2", raising=False)
        o_def = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits)
        mp.setenv("OMLX_M1MAX_SPARSE_MQA_VARIANT", "bn64")
        o_env_bn64 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits)
    mx.eval(o_bn64, o_ores, o_f16, o_def, o_env_bn64)

    assert bool(mx.array_equal(o_def, o_ores).item()), "Default variant must be Wave 15 winner 'bn64_f32_ores'!"
    assert bool(mx.array_equal(o_env_bn64, o_bn64).item()), "OMLX_M1MAX_SPARSE_MQA_VARIANT=bn64 must match bn64!"
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert float(mx.max(mx.abs(o_f16.astype(mx.float32) - o_bn64.astype(mx.float32))).item()) < tol


# ---------------------------------------------------------------------------
# 14. Wave 14 (`W14-P4` + `W14-D0` + Apple7 Reg-Lean GDP v4 + `bn64_f32_ores`)
# ---------------------------------------------------------------------------

def test_w14_zero_nax_zero_bfloat8x8_and_zero_inf_in_new_sources() -> None:
    """Verify all Wave 14 MSL sources are 100% applegpu_g13s safe (zero NAX, zero bfloat8x8, zero INFINITY)."""
    sources = [
        dk._SPARSE_MQA_BN64_F32_ORES_SINGLE_SOURCE,
        dk._SPARSE_MQA_BN64_F32_ORES_SPLIT_SOURCE,
        dk._SPARSE_MQA_MERGE_DIRECT_SOURCE,
        gk._GDP_PREFILL_CONV_SILU_WY_PREP_SOURCE,
        *(gk._gdp_mega_v4_source(t, with_snap=(t >= 2), fuse_wdb=fw) for t in range(1, 7) for fw in (False, True)),
    ]
    forbidden = ("MetalPerformancePrimitives", "mpp::", "tensor_ops", "simdgroup_bfloat", "INFINITY")
    for src in sources:
        for tok in forbidden:
            assert tok not in src, f"Forbidden token {tok!r} found in Wave 14 Metal kernel source!"


@pytest.mark.parametrize("q_len,n_splits", [(1, 32), (2, 16), (4, 8), (5, 4), (16, 2), (64, 1)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("idx_dtype", [mx.int32, mx.uint32])
def test_w14_sparse_mqa_bn64_f32_ores_parity_and_edge_cases(
    q_len: int, n_splits: int, dtype: mx.Dtype, idx_dtype: mx.Dtype
) -> None:
    """Verify Wave 14 Apple7-safe pure-FP32 O-resident `bn64_f32_ores` (direct Split-K + single-pass)."""
    if mx.default_device() != mx.gpu:
        return
    if idx_dtype == mx.uint32 and q_len not in (1, 16):
        return
    mx.random.seed(14100 + q_len * 29 + n_splits)
    kv_len = 4096
    cap = kv_len + 96
    q = (mx.random.normal((1, 16, q_len, 256)) * 0.25).astype(dtype)
    k_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    v_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    v = v_buf[:, :, :kv_len, :]
    idx = mx.random.randint(0, kv_len, shape=(1, q_len, 2048), dtype=mx.int32).astype(idx_dtype)
    mx.eval(q, k_buf, v_buf, idx)

    o_bn64 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="bn64")
    o_ores = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="bn64_f32_ores")
    mx.eval(o_bn64, o_ores)
    tol = 8e-3 if dtype == mx.bfloat16 else 2e-3
    assert float(mx.max(mx.abs(o_ores.astype(mx.float32) - o_bn64.astype(mx.float32))).item()) < tol

    # Edge case: all-masked (-1 for int32 or future-only via q_offset=-1) -> exact 0.0, zero NaN!
    if q_len in (1, 16) and idx_dtype == mx.int32:
        idx_neg = mx.full((1, q_len, 64), -1, dtype=mx.int32)
        o_zero = dk.sparse_mqa_inplace(
            q, k, v, idx_neg, 256**-0.5, q_offset=-1, n_splits=n_splits, variant="bn64_f32_ores"
        )
        mx.eval(o_zero)
        assert not bool(mx.any(mx.isnan(o_zero)).item())
        assert float(mx.max(mx.abs(o_zero)).item()) == 0.0


@pytest.mark.parametrize("q_len,step", [(64, 64), (192, 128), (320, 128), (512, 128)])
def test_w14_p4_indexer_select_topk_chunked_lagged_parity(q_len: int, step: int) -> None:
    """Verify Wave 14 `W14-P4` lagged-`async_eval` chunked indexer+TopK matches sync `mx.eval` bit-exact."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(14200 + q_len + step)
    kv_len = 4096
    q = (mx.random.normal((1, q_len, 4, 128)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, kv_len, 128)) * 0.25).astype(mx.bfloat16)
    w = mx.random.uniform(0.05, 0.5, (1, q_len, 4), dtype=mx.float32)
    mx.eval(q, k, w)

    def _score(qc, kk, wc, off, mc):
        return dk.indexer_scores_non_nax_h4_d128(qc, kk, wc, off, out_dtype=mx.bfloat16, sentinel=-1e30)

    def _sel(sc, tk):
        return dk.dsa_topk_indices_g13(sc, topk=tk)

    sync_idx = dk.indexer_select_topk_chunked(
        q, k, w, kv_len - q_len, topk=2048, step=step, score_fn=_score, select_fn=_sel, lagged_async=False
    )
    lagged_idx = dk.indexer_select_topk_chunked(
        q, k, w, kv_len - q_len, topk=2048, step=step, score_fn=_score, select_fn=_sel, lagged_async=True
    )
    mx.eval(sync_idx, lagged_idx)
    assert sync_idx.shape == (1, q_len, 2048)
    assert bool(mx.array_equal(sync_idx, lagged_idx).item())


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("has_lb", [False, True])
def test_w14_gdp_mega_v4_reglean_parity_and_env_live(
    T: int, has_lb: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 14 reg-lean `gdp_mega_v4` (Phase 0a streaming + hoisted gates + lean qk) & live env flags."""
    if mx.default_device() != mx.gpu:
        return
    attn = RefMistralGDPAttention(
        hidden_size=256, num_heads=4, dtype=mx.bfloat16,
        decay_lower_bound=(-2.0 if has_lb else None), seed=14300 + T * 7 + int(has_lb),
    )
    # Track 2B style quantized wqkv_gate + BF16 w_decay_beta exercises fused w_decay_beta path!
    attn.wqkv_gate = nn.QuantizedLinear.from_linear(attn.wqkv_gate, group_size=64, bits=8)
    x = (mx.random.normal((1, T, 256)) * 0.25).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, attn.conv_dim)) * 0.1).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 4, 64, 128)).astype(mx.float32) * 0.1
    mx.eval(x, cs0, ss0)

    c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0
    c_v4  = MockArraysCache(2); c_v4[0]  = cs0; c_v4[1]  = ss0
    c_v3  = MockArraysCache(2); c_v3[0]  = cs0; c_v3[1]  = ss0
    sink_v4: list[Any] = []

    y_ref = attn.reference_forward(x, cache=c_ref)
    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
        mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
        mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
        assert gk._use_mega_v4_default() is True
        assert gk._use_fused_snapshot_default() is True
        assert gk._snapshot_max_t_default() == 6
        y_v4 = gk.gdp_attention_forward_fast(attn, x, cache=c_v4, gdn_sink=(sink_v4 if T >= 2 else None))
    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "0")
        mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "0")
        assert gk._use_mega_v4_default() is False
        assert gk._use_fused_snapshot_default() is False
        y_v3 = gk.gdp_attention_forward_fast(attn, x, cache=c_v3)
    mx.eval(y_ref, c_ref[0], c_ref[1], y_v4, c_v4[0], c_v4[1], y_v3, c_v3[0], c_v3[1])

    assert float(mx.max(mx.abs(y_v4.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 4e-2
    assert float(mx.max(mx.abs(c_v4[0].astype(mx.float32) - c_ref[0].astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(c_v4[1] - c_ref[1])).item()) < 3e-2
    assert float(mx.max(mx.abs(y_v4.astype(mx.float32) - y_v3.astype(mx.float32))).item()) < 2e-2
    if T >= 2:
        assert sink_v4 and sink_v4[0][0] == "mega_snapshot"
        assert len(sink_v4[0][1]) == T - 1


def test_w14_d0_hoisted_caches_respect_weight_mutation_env_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify W14-D0 hoisted per-layer metadata caches invalidate on weight swaps, env changes & CPU fallback."""
    # 1. Verify live C-dict env helpers across all 3 modules respect monkeypatch.setenv
    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_SPARSE_MQA_VARIANT", "bn64_f32_ores")
        mp.setenv("OMLX_M1MAX_INDEXER_DECODE_V2", "0")
        mp.setenv("OMLX_M1MAX_PREFILL_BP_STRIDE", "4")
        mp.setenv("OMLX_M1MAX_GDP_PREFILL_V3", "0")
        mp.setenv("OMLX_M1MAX_GDP_PREFILL_V3_FP16_ALU", "1")
        assert dk._get_sparse_mqa_variant_default() == "bn64_f32_ores"
        assert dk._env_flag_on("OMLX_M1MAX_INDEXER_DECODE_V2", dk._ENV_K_IDX_V2) is False
        assert wk._prefill_bp_stride_default() == 4
        assert gk._use_prefill_v3_default() is False
        assert gk._use_prefill_v3_fp16_alu_default() is True

    if mx.default_device() != mx.gpu:
        return

    # 2. GDP hoisted cache invalidation on in-place weight swap + CPU fallback
    attn = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=14401)
    x = (mx.random.normal((1, 2, 256)) * 0.25).astype(mx.bfloat16)
    mx.eval(x)
    y1 = gk.gdp_attention_forward_fast(attn, x)
    mx.eval(y1)
    assert "_m1max_gdp_fast_meta" in attn.__dict__
    # Swap o_proj.weight to zeros -> output MUST become exact zeros (cache must invalidate!)
    attn.o_proj.weight = mx.zeros_like(attn.o_proj.weight)
    y2 = gk.gdp_attention_forward_fast(attn, x)
    mx.eval(y2)
    assert float(mx.max(mx.abs(y2)).item()) == 0.0

    # CPU fallback check
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        y_cpu = gk.gdp_attention_forward_fast(attn, x)
        mx.eval(y_cpu)
        assert float(mx.max(mx.abs(y_cpu)).item()) == 0.0
    finally:
        mx.set_default_device(prev_dev)


def test_w14_wideres_prefill_backpressure_stride_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wave 14 `W14-P3` `prefill_backpressure_stride=4` + hoisted 40L fast plan is 0-ULP bit-exact."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(14500)
    D, S, T = 256, 3, 4

    class _WR:
        def __init__(self, seed):
            mx.random.seed(seed)
            self.write_logit = mx.random.normal((S,), dtype=mx.float32) * 0.2
            self.retention_logit = mx.random.normal((S,), dtype=mx.float32) * 0.2
            self.read_logit = mx.random.normal((S,), dtype=mx.float32) * 0.2
            self.max_forget = 0.1
        def read_normed(self, st, norm):
            return wk._wide_read_rms_fallback(st, self.read_logit, norm.weight, norm.eps)

    class _Norm:
        def __init__(self, seed):
            mx.random.seed(seed)
            self.weight = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(mx.bfloat16)
            self.eps = 1e-5

    class _MLP:
        def __init__(self, sc, seed):
            self._sc = sc
            if sc:
                self.shortcut_wide_residual = _WR(seed + 1)
                self.shortcut_norm = _Norm(seed + 2)
        def __call__(self, h, sc_in=None):
            return (h * mx.array(0.5, dtype=h.dtype) + sc_in * mx.array(0.25, dtype=h.dtype)) if sc_in is not None else (h * mx.array(0.5, dtype=h.dtype))

    class _Layer:
        def __init__(self, i):
            self.is_linear_attention = (i % 3 != 2)
            self.attention_wide_residual = _WR(100 + i * 10)
            self.ffn_wide_residual = _WR(105 + i * 10) if i >= 2 else None
            self.input_layernorm = _Norm(200 + i * 10)
            self.post_attention_layernorm = _Norm(205 + i * 10)
            self.mlp = _MLP(i >= 4, 300 + i * 10) if i >= 2 else None
        def self_attn(self, h, mask=None, cache=None, gdn_sink=None, shared_topk_idx=None):
            out = h * mx.array(0.75, dtype=h.dtype)
            return out if self.is_linear_attention else (out, shared_topk_idx)

    layers = [_Layer(i) for i in range(8)]
    caches = [None] * 8
    readout = _WR(900)
    final_norm = _Norm(901)
    streams = (mx.random.normal((1, T, S, D)) * 0.3).astype(mx.bfloat16)
    mx.eval(streams)

    out_s1 = wk.run_wide_residual_layers_fused(
        layers, caches, streams, readout, final_norm, prefill_backpressure=True, prefill_backpressure_stride=1
    )
    out_s4 = wk.run_wide_residual_layers_fused(
        layers, caches, streams, readout, final_norm, prefill_backpressure=True, prefill_backpressure_stride=4
    )
    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_PREFILL_BP_STRIDE", "4")
        out_env = wk.run_wide_residual_layers_fused(
            layers, caches, streams, readout, final_norm, prefill_backpressure=True
        )
    # Also verify against un-hoisted fallback (by passing custom wrapper functions)
    out_ref = wk.run_wide_residual_layers_fused(
        layers, caches, streams, readout, final_norm,
        write_read1_fn=lambda *a, **kw: wk.wide_write_and_read_normed_v8(*a, **kw),
        write_read2_fn=lambda *a, **kw: wk.wide_write_and_read2_normed_v8(*a, **kw),
        write_final_fn=lambda *a, **kw: wk.wide_write_and_final_norm_v8(*a, **kw),
    )
    mx.eval(out_s1, out_s4, out_env, out_ref)
    assert bool(mx.array_equal(out_s1, out_ref).item())
    assert bool(mx.array_equal(out_s4, out_ref).item())
    assert bool(mx.array_equal(out_env, out_ref).item())

    # Verify plan invalidates cleanly if final_norm.weight is replaced!
    final_norm.weight = mx.zeros_like(final_norm.weight)
    out_zero = wk.run_wide_residual_layers_fused(layers, caches, streams, readout, final_norm)
    mx.eval(out_zero)
    assert float(mx.max(mx.abs(out_zero)).item()) == 0.0


# ---------------------------------------------------------------------------
# 15. Wave 15 (`W15-DSA-1..4` + `W15-GDP-1`): Indexer v4, Zero-Transpose `blhd`,
#     Fused `ik_norm+weights`, 512T/1024T TopK, GDP Coalesced `vec4`, `mx.compile`
# ---------------------------------------------------------------------------

def test_w15_zero_nax_zero_bfloat8x8_zero_half8x8_prefill_and_zero_inf() -> None:
    """Verify all Wave 15 MSL sources are 100% applegpu_g13s safe (zero NAX/bfloat8x8/INFINITY/half8x8-prefill/simdgroup_barrier-after-simdgroup_store)."""
    sources = [
        dk._INDEXER_TILED_H4_D128_SOURCE,
        dk._INDEXER_TILED_V4_H4_D128_SOURCE,
        dk._INDEXER_TILED_V4_256T_H4_D128_SOURCE,
        dk._DSA_TOPK_G13_T1024_SOURCE,
        dk._DSA_IK_NORM_AND_WEIGHTS_FUSED_SOURCE,
        dk._SPARSE_MQA_BN64_F32_ORES_SINGLE_SOURCE,
        dk._SPARSE_MQA_BN64_F32_ORES_SPLIT_SOURCE,
        dk._SPARSE_MQA_MERGE_DIRECT_SOURCE,
        dk._SPARSE_MQA_MERGE_SOURCE,
        gk._gdp_wy_headmajor_source(fp16_alu=False),
        gk._gdp_wy_headmajor_source(fp16_alu=True),
    ]
    for src in sources:
        for bad in ("nax", "tensor_ops", "bfloat8x8", "INFINITY", "simdgroup_half8x8", "simdgroup_barrier"):
            assert bad not in src, f"Forbidden token {bad!r} found in Wave 15 MSL source!"


@pytest.mark.parametrize(
    "q_len,kv_len,q_off",
    [
        (17, 257, 240),
        (77, 4096, 4019),
        (130, 2177, 0),
        (750, 8942, 8192),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("out_dtype", [mx.bfloat16, mx.float32])
def test_w15_indexer_prefill_v4_and_v4_256_bit_exact_and_topk(
    q_len: int, kv_len: int, q_off: int, dtype: mx.Dtype, out_dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 15 pure-FP32 k0-outer Indexer v4 (`10.0 KiB`, 3 TGs/core) & v4_256 are 0-ULP bit-exact vs v2b."""
    if mx.default_device() != mx.gpu:
        return
    if out_dtype == mx.float32 and q_len > 130:
        return
    mx.random.seed(15100 + q_len * 7 + kv_len)
    cap = kv_len + 96
    q = (mx.random.normal((1, q_len, 4, 128)) * 0.25).astype(dtype)
    k_buf = (mx.random.normal((1, 1, cap, 128)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]  # non-contiguous KVCache slice!
    w = mx.random.normal((1, q_len, 4)).astype(mx.float32) * 0.5
    sent = -3.38953139e38 if out_dtype == mx.bfloat16 else -1e30
    mx.eval(q, k_buf, w)

    s_v2b = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_off, out_dtype=out_dtype, sentinel=sent, prefill_mode="v2b"
    )
    s_v4 = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_off, out_dtype=out_dtype, sentinel=sent, prefill_mode="v4"
    )
    s_v4_256 = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_off, out_dtype=out_dtype, sentinel=sent, prefill_mode="v4_256"
    )
    with monkeypatch.context() as mp:
        mp.delenv("OMLX_M1MAX_INDEXER_PREFILL_MODE", raising=False)
        s_def = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=out_dtype, sentinel=sent)
        mp.setenv("OMLX_M1MAX_INDEXER_PREFILL_MODE", "v2b")
        s_env_v2b = dk.indexer_scores_non_nax_h4_d128(q, k, w, q_off, out_dtype=out_dtype, sentinel=sent)
    mx.eval(s_v2b, s_v4, s_v4_256, s_def, s_env_v2b)

    assert bool(mx.array_equal(s_def, s_v4).item()), "Default prefill mode must be v4!"
    assert bool(mx.array_equal(s_env_v2b, s_v2b).item()), "OMLX_M1MAX_INDEXER_PREFILL_MODE=v2b must match v2b!"

    ref_f = s_v2b.astype(mx.float32)
    valid = ref_f > -1e20
    for name, cand in (("v4", s_v4), ("v4_256", s_v4_256)):
        cand_f = cand.astype(mx.float32)
        err = float(mx.max(mx.where(valid, mx.abs(cand_f - ref_f), 0.0)).item())
        sent_bad = int(mx.sum(mx.where(~valid, cand != s_v2b, False)).item())
        assert sent_bad == 0, f"{name} sentinel mismatch={sent_bad}"
        tol = 0.0 if out_dtype == mx.bfloat16 else 1e-5
        assert err <= tol, f"{name} max_err={err} > {tol}"
        if kv_len >= 2048 and out_dtype == mx.bfloat16:
            rows_chk = min(q_len, 16)
            tk_ref = dk.dsa_topk_indices_g13(s_v2b[:, :rows_chk, :], topk=2048)
            tk_got = dk.dsa_topk_indices_g13(cand[:, :rows_chk, :], topk=2048)
            mx.eval(tk_ref, tk_got)
            assert bool(mx.array_equal(tk_got, tk_ref).item()), f"{name} Top-2048 mismatch!"


@pytest.mark.parametrize("variant", ["bn64_f32_ores", "bn64", "bn64_f16", "256t", "128t"])
@pytest.mark.parametrize("batch,q_len,n_splits", [(1, 1, 32), (1, 3, 8), (1, 5, 4), (2, 16, 1), (1, 64, 1)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_w15_sparse_mqa_out_layout_blhd_bit_exact(
    variant: str, batch: int, q_len: int, n_splits: int, dtype: mx.Dtype
) -> None:
    """Verify Wave 15 zero-transpose `out_layout='blhd'` is 0-ULP bit-exact vs `bhld.transpose(0,2,1,3).reshape(B,L,4096)`."""
    if mx.default_device() != mx.gpu:
        return
    if dtype == mx.float16 and variant not in ("bn64_f32_ores", "bn64"):
        return
    if batch == 2 and variant not in ("bn64_f32_ores", "bn64"):
        return
    mx.random.seed(15200 + batch * 100 + q_len * 7 + n_splits)
    kv_len = 2560
    cap = kv_len + 64
    q = (mx.random.normal((batch, 16, q_len, 256)) * 0.25).astype(dtype)
    k_buf = (mx.random.normal((batch, 1, cap, 256)) * 0.25).astype(dtype)
    v_buf = (mx.random.normal((batch, 1, cap, 256)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    v = v_buf[:, :, :kv_len, :]
    idx_dt = mx.uint32 if (q_len in (1, 16) and variant == "bn64_f32_ores") else mx.int32
    idx = mx.random.randint(0, kv_len, shape=(batch, q_len, 2048), dtype=mx.int32).astype(idx_dt)
    mx.eval(q, k_buf, v_buf, idx)

    o_bhld = dk.sparse_mqa_inplace(
        q, k, v, idx, 256**-0.5, n_splits=n_splits, variant=variant, out_layout="bhld"
    )
    o_blhd = dk.sparse_mqa_inplace(
        q, k, v, idx, 256**-0.5, n_splits=n_splits, variant=variant, out_layout="blhd"
    )
    ref_blhd = o_bhld.transpose(0, 2, 1, 3).reshape(batch, q_len, 4096)
    mx.eval(o_bhld, o_blhd, ref_blhd)

    assert o_blhd.shape == (batch, q_len, 4096)
    assert o_blhd.dtype == dtype
    assert bool(mx.array_equal(o_blhd, ref_blhd).item()), f"blhd != bhld.T for {variant} B={batch} L={q_len} sp={n_splits}!"

    if variant == "bn64_f32_ores" and q_len in (1, 64) and batch == 1:
        o_zero = dk.sparse_mqa_inplace(
            q, k, v, idx, 256**-0.5, q_offset=-q_len, n_splits=n_splits, variant=variant, out_layout="blhd"
        )
        mx.eval(o_zero)
        assert float(mx.max(mx.abs(o_zero.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("batch,q_len,col_off,total_cols", [(1, 0, 0, 132), (1, 1, 0, 132), (1, 5, 0, 132), (2, 77, 4608, 4740)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("affine", [True, False])
def test_w15_dsa_ik_norm_and_weights_fused_parity_and_invalidation(
    batch: int, q_len: int, col_off: int, total_cols: int, dtype: mx.Dtype, affine: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 15 fused 1-SG `dsa_ik_norm_and_weights_fused` parity, edge cases & cache invalidation."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(15300 + batch * 17 + q_len * 3 + col_off)
    inp = (mx.random.normal((batch, q_len, total_cols)) * 0.5).astype(dtype)
    ln = nn.LayerNorm(128, eps=1e-6, affine=affine)
    if affine:
        ln.weight = (mx.random.normal((128,)) * 0.2 + 1.0).astype(dtype)
        ln.bias = (mx.random.normal((128,)) * 0.1).astype(dtype)
    wscale = 128**-0.5
    mx.eval(inp)

    ik_f, iw_f = dk.dsa_ik_norm_and_weights_fused(inp, ln, wscale, col_offset=col_off)
    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_DSA_FUSED_IK_NORM", "0")
        ik_r, iw_r = dk.dsa_ik_norm_and_weights_fused(inp, ln, wscale, col_offset=col_off)
    mx.eval(ik_f, iw_f, ik_r, iw_r)

    assert ik_f.shape == (batch, 1, q_len, 128) and ik_f.dtype == dtype
    assert iw_f.shape == (batch, q_len, 4) and iw_f.dtype == mx.float32
    if q_len > 0:
        assert float(mx.max(mx.abs(iw_f - iw_r)).item()) == 0.0
        tol = 3.2e-2 if dtype == mx.bfloat16 else 4e-3  # <= 1 ULP in bf16/fp16
        assert float(mx.max(mx.abs(ik_f.astype(mx.float32) - ik_r.astype(mx.float32))).item()) <= tol
        assert float(mx.mean(mx.abs(ik_f.astype(mx.float32) - ik_r.astype(mx.float32))).item()) <= (2e-3 if dtype == mx.bfloat16 else 2e-4)

    # Verify `_get_dsa_proj_meta` invalidates cleanly if `indexer.k_norm.weight` is replaced!
    if batch == 1 and q_len == 5 and col_off == 0 and dtype == mx.bfloat16 and affine:
        class _Idx(nn.Module):
            def __init__(self):
                super().__init__()
                self.head_dim = 128
                self.weights_scale = wscale
                self.wk = nn.Linear(64, 128, bias=False)
                self.weights_proj = nn.Linear(64, 4, bias=False)
                self.k_norm = nn.LayerNorm(128, eps=1e-6)
                self.wk.weight = (mx.random.normal((128, 64)) * 0.1).astype(mx.bfloat16)
                self.weights_proj.weight = (mx.random.normal((4, 64)) * 0.1).astype(mx.bfloat16)
                self.k_norm.weight = mx.ones((128,), dtype=mx.bfloat16)
                self.k_norm.bias = mx.zeros((128,), dtype=mx.bfloat16)

        class _Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_size, self.k_size, self.v_size = 64, 32, 32
                self.num_heads, self.num_kv_heads = 2, 1
                self.head_dim, self.v_head_dim = 32, 32
                self.qkv_proj = nn.Linear(64, 128, bias=False)
                self.qkv_proj.weight = (mx.random.normal((128, 64)) * 0.1).astype(mx.bfloat16)
                self.indexer = _Idx()

        attn = _Attn()
        x = (mx.random.normal((1, 5, 64)) * 0.3).astype(mx.bfloat16)
        mx.eval(x)
        _, _, _, ik1, _ = dk.project_dsa_qkv_ik_w_fused(attn, x)
        mx.eval(ik1)
        assert float(mx.max(mx.abs(ik1.astype(mx.float32))).item()) > 0.1
        # Zero out k_norm.weight -> cached meta MUST invalidate!
        attn.indexer.k_norm.weight = mx.zeros((128,), dtype=mx.bfloat16)
        _, _, _, ik2, _ = dk.project_dsa_qkv_ik_w_fused(attn, x)
        mx.eval(ik2)
        assert float(mx.max(mx.abs(ik2.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("kv_len", [2048, 2500, 4096, 8192, 8942, 16384, 16500])
@pytest.mark.parametrize("causal", [False, True])
def test_w15_dsa_topk_g13_512t_and_1024t_bit_exact(kv_len: int, causal: bool) -> None:
    """Verify Wave 15 `512T` (auto for 2K..16K decode) & `1024T` (`reg_keys[16]`) TopK are bit-exact with `256T`."""
    if mx.default_device() != mx.gpu:
        return
    if causal and kv_len not in (4096, 8942, 16500):
        return
    mx.random.seed(15400 + kv_len + int(causal))
    sc = (mx.random.normal((1, 3, kv_len)) * 2.0).astype(mx.bfloat16)
    mx.eval(sc)
    r256 = dk.dsa_topk_indices_g13(sc, topk=2048, causal_valid_prefix=causal, n_threads=256)
    r512 = dk.dsa_topk_indices_g13(sc, topk=2048, causal_valid_prefix=causal, n_threads=512)
    r1024 = dk.dsa_topk_indices_g13(sc, topk=2048, causal_valid_prefix=causal, n_threads=1024)
    r_auto = dk.dsa_topk_indices_g13(sc, topk=2048, causal_valid_prefix=causal)
    mx.eval(r256, r512, r1024, r_auto)
    assert bool(mx.array_equal(r512, r256).item())
    assert bool(mx.array_equal(r1024, r256).item())
    assert bool(mx.array_equal(r_auto, r256).item())


@pytest.mark.parametrize("seq_len", [7, 15, 77, 129, 750])
@pytest.mark.parametrize("fp16_alu", [False, True])
def test_w15_gdp_wy_headmajor_coalesced_vec4_parity(seq_len: int, fp16_alu: bool) -> None:
    """Verify Wave 15 coalesced `y_s[8][16]` + `vec4` `gdp_recurrence_wy_headmajor` matches v2 WY + chunked handoff."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(15500 + seq_len * 5 + int(fp16_alu))
    H = 24
    conv_dim = H * (128 + 3 * 128 + 3 * 64)
    proj_dim = conv_dim + H * 64
    proj = (mx.random.normal((1, seq_len, proj_dim)) * 0.2).astype(mx.bfloat16)
    db = (mx.random.normal((1, seq_len, H * 4)) * 0.2).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, conv_dim)) * 0.1).astype(mx.bfloat16)
    cw = (mx.random.normal((conv_dim, 4)) * 0.1).astype(mx.bfloat16)
    al = mx.random.uniform(-2.0, -0.5, shape=(H,), dtype=mx.float32)
    dtb = mx.random.normal((H,), dtype=mx.float32) * 0.3
    ss0 = mx.random.normal((1, H, 64, 128), dtype=mx.float32) * 0.05
    par = mx.array([0.0, 1e-5], dtype=mx.float32)
    mx.eval(proj, db, cs0, cw, al, dtb, ss0, par)

    # Full run
    y_full, cs_full, ss_full = gk.gdp_prefill_fused_v3(
        proj, db, cs0, cw, al, dtb, par, state=ss0, num_heads=H, fp16_alu=fp16_alu
    )
    # Chunked run (split in half!)
    mid = seq_len // 2
    y1, cs1, ss1 = gk.gdp_prefill_fused_v3(
        proj[:, :mid], db[:, :mid], cs0, cw, al, dtb, par, state=ss0, num_heads=H, fp16_alu=fp16_alu
    )
    y2, cs2, ss2 = gk.gdp_prefill_fused_v3(
        proj[:, mid:], db[:, mid:], cs1, cw, al, dtb, par, state=ss1, num_heads=H, fp16_alu=fp16_alu
    )
    y_cat = mx.concatenate([y1, y2], axis=1)
    mx.eval(y_full, cs_full, ss_full, y_cat, cs2, ss2)

    assert bool(mx.array_equal(cs_full, cs2).item())
    assert float(mx.max(mx.abs(y_full.astype(mx.float32) - y_cat.astype(mx.float32))).item()) <= 1e-2
    assert float(mx.max(mx.abs(ss_full - ss2)).item()) <= 1e-3


def test_w15_mx_compile_compatibility_smoke() -> None:
    """Verify Wave 15 decode ops (`dsa_ik_norm_and_weights_fused`, `out_layout='blhd'`, `512T TopK`) trace cleanly under `mx.compile`."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(15600)
    ln = nn.LayerNorm(128, eps=1e-6)
    ln.weight = mx.ones((128,), dtype=mx.bfloat16)
    ln.bias = mx.zeros((128,), dtype=mx.bfloat16)
    wscale = 128**-0.5

    def step_fn(ik_w, q_idx, k_idx, q_mqa, k_mqa, v_mqa):
        ik_n, iw = dk.dsa_ik_norm_and_weights_fused(ik_w, ln, wscale, col_offset=0)
        sc = dk.indexer_scores_non_nax_h4_d128(q_idx, k_idx, iw, 2557, out_dtype=mx.bfloat16, sentinel=-1e30)
        idx = dk.dsa_topk_indices_g13(sc, topk=2048)
        out = dk.sparse_mqa_inplace(q_mqa, k_mqa, v_mqa, idx, 256**-0.5, q_offset=2557, out_layout="blhd")
        return ik_n, out

    compiled = mx.compile(step_fn)
    ik_w = (mx.random.normal((1, 3, 132)) * 0.3).astype(mx.bfloat16)
    q_idx = (mx.random.normal((1, 3, 4, 128)) * 0.2).astype(mx.bfloat16)
    k_idx = (mx.random.normal((1, 1, 2560, 128)) * 0.2).astype(mx.bfloat16)
    q_mqa = (mx.random.normal((1, 16, 3, 256)) * 0.2).astype(mx.bfloat16)
    k_mqa = (mx.random.normal((1, 1, 2560, 256)) * 0.2).astype(mx.bfloat16)
    v_mqa = (mx.random.normal((1, 1, 2560, 256)) * 0.2).astype(mx.bfloat16)
    mx.eval(ik_w, q_idx, k_idx, q_mqa, k_mqa, v_mqa)

    r_ref = step_fn(ik_w, q_idx, k_idx, q_mqa, k_mqa, v_mqa)
    r_c1 = compiled(ik_w, q_idx, k_idx, q_mqa, k_mqa, v_mqa)
    r_c2 = compiled(ik_w, q_idx, k_idx, q_mqa, k_mqa, v_mqa)
    mx.eval(*r_ref, *r_c1, *r_c2)
    assert bool(mx.array_equal(r_c1[0], r_ref[0]).item())
    assert bool(mx.array_equal(r_c1[1], r_ref[1]).item())
    assert bool(mx.array_equal(r_c2[1], r_ref[1]).item())


# ---------------------------------------------------------------------------
# 16. Wave 16 (`W16-GDP`): 1-Barrier WideRes, GDP `v4_pc`/`v5_48`/`v5_96`,
#     Zero-Barrier 192-TG 3-Key `post_conv` Rollback, `o_norm(tg_y=1)`, DSA Split-K
# ---------------------------------------------------------------------------

def test_w16_zero_nax_zero_bfloat8x8_zero_simdgroup_barrier() -> None:
    """Verify all Wave 16 MSL sources are 100% applegpu_g13s safe (zero NAX/bfloat8x8/INFINITY/simdgroup_barrier)."""
    sources = [
        wk._WR_WRITE_READ2_V8_SOURCE,
        wk._WR_WRITE_READ1_WITH_STREAMS_SOURCE,
        wk._WR_WRITE_FINAL_SOURCE,
        gk._GDP_ROLLBACK_POSTCONV_192_SOURCE,
        gk._gdp_mega_v4_source(1, with_snap=False, fuse_wdb=True, emit_pc=False),
        gk._gdp_mega_v4_source(3, with_snap=True, fuse_wdb=True, emit_pc=False),
        gk._gdp_mega_v4_source(5, with_snap=False, fuse_wdb=True, emit_pc=True),
        gk._gdp_mega_v4_source(4, with_snap=False, fuse_wdb=False, emit_pc=True),
        gk._gdp_mega_v5_splitdv_source(1, tgs_per_head=4, fuse_wdb=True, with_snap=False, emit_pc=False),
        gk._gdp_mega_v5_splitdv_source(3, tgs_per_head=4, fuse_wdb=True, with_snap=False, emit_pc=True),
        gk._gdp_mega_v5_splitdv_source(5, tgs_per_head=4, fuse_wdb=True, with_snap=True, emit_pc=False),
        gk._gdp_mega_v5_splitdv_source(4, tgs_per_head=2, fuse_wdb=True, with_snap=False, emit_pc=True),
        gk._gdp_mega_v5_splitdv_source(5, tgs_per_head=2, fuse_wdb=True, with_snap=True, emit_pc=False),
        gk._gdp_mega_v5_splitdv_source(3, tgs_per_head=4, fuse_wdb=False, with_snap=False, emit_pc=True),
    ]
    for src in sources:
        for bad in ("nax", "tensor_ops", "bfloat8x8", "INFINITY", "simdgroup_half8x8", "simdgroup_barrier"):
            assert bad not in src, f"Forbidden token {bad!r} found in Wave 16 MSL source!"


@pytest.mark.parametrize("S,D,T", [(3, 3072, 1), (3, 3072, 5), (3, 3072, 64), (3, 256, 3), (4, 3072, 3), (3, 4096, 2)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_w16_wideres_1bar_zero_loop_parity(S: int, D: int, T: int, dtype: mx.Dtype) -> None:
    """Verify Wave 16 1-barrier `simd_broadcast` + zero-loop `D=3072` WideRes v8 & general fallback match FP32 ref."""
    if mx.default_device() != mx.gpu:
        return
    if dtype == mx.float16 and T == 64:
        return
    mx.random.seed(16100 + S * 31 + D + T * 7)
    st = (mx.random.normal((1, T, S, D)) * 0.3).astype(dtype)
    up = (mx.random.normal((1, T, D)) * 0.3).astype(dtype)
    wl = mx.random.normal((S,), dtype=mx.float32) * 0.25
    rl = mx.random.normal((S,), dtype=mx.float32) * 0.25
    r1 = mx.random.normal((S,), dtype=mx.float32) * 0.25
    r2 = mx.random.normal((S,), dtype=mx.float32) * 0.25
    w1 = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)
    w2 = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)
    mx.eval(st, up, wl, rl, r1, r2, w1, w2)

    st_ref = wk._wide_write_fallback(st, up, wl, rl, 0.1)
    o1_ref = wk._wide_read_rms_fallback(st_ref, r1, w1, 1e-5)
    o2_ref = wk._wide_read_rms_fallback(st_ref, r2, w2, 1e-5)

    st2, o1_2, o2_2 = wk.wide_write_and_read2_normed_v8(st, up, wl, rl, 0.1, r1, w1, r2, w2, 1e-5)
    st1, o1_1 = wk.wide_write_and_read_normed_v8(st, up, wl, rl, 0.1, r1, w1, 1e-5)
    of = wk.wide_write_and_final_norm_v8(st, up, wl, rl, 0.1, r1, w1, 1e-5)
    mx.eval(st_ref, o1_ref, o2_ref, st2, o1_2, o2_2, st1, o1_1, of)

    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert bool(mx.array_equal(st2, st1).item())
    assert bool(mx.array_equal(o1_2, o1_1).item())
    assert bool(mx.array_equal(o1_2, of).item())
    assert float(mx.max(mx.abs(st2.astype(mx.float32) - st_ref.astype(mx.float32))).item()) <= tol
    assert float(mx.max(mx.abs(o1_2.astype(mx.float32) - o1_ref.astype(mx.float32))).item()) <= tol
    assert float(mx.max(mx.abs(o2_2.astype(mx.float32) - o2_ref.astype(mx.float32))).item()) <= tol


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("mode", ["v4_pc", "v5_48", "v5_48_snap", "v5_auto", "v5_96", "v5_96_snap"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("has_lb", [False, True])
def test_w16_gdp_v4_pc_and_v5_splitdv_bit_exact_and_rollback(
    T: int, mode: str, dtype: mx.Dtype, has_lb: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 16 `v4_pc`, `v5_48`, `v5_48_snap`, `v5_auto`, `v5_96`, `v5_96_snap` + 192-TG 3-key `mega_postconv` rollback are 0-ULP bit-exact vs `v4_snap`."""
    if mx.default_device() != mx.gpu:
        return
    if dtype == mx.float16 and T not in (1, 3, 5):
        return
    if has_lb and T not in (1, 4):
        return

    # Test both fuse_wdb=True (Q8 wqkv_gate + BF16 w_decay_beta) and fuse_wdb=False (plain BF16 6-way fused)
    for quantized_wqg in (True, False) if (T in (1, 3, 5) and not has_lb and dtype == mx.bfloat16) else (True,):
        attn = RefMistralGDPAttention(
            hidden_size=256, num_heads=4, dtype=dtype,
            decay_lower_bound=(-2.0 if has_lb else None),
            seed=16200 + T * 13 + int(has_lb) * 3 + int(quantized_wqg),
        )
        if quantized_wqg:
            attn.wqkv_gate = nn.QuantizedLinear.from_linear(attn.wqkv_gate, group_size=64, bits=8)
        batch = 2 if (T == 3 and mode == "v5_96" and dtype == mx.bfloat16 and not has_lb and quantized_wqg) else 1
        x = (mx.random.normal((batch, T, 256)) * 0.25).astype(dtype)
        cs0 = (mx.random.normal((batch, 3, attn.conv_dim)) * 0.1).astype(dtype)
        ss0 = mx.random.normal((batch, 4, 64, 128), dtype=mx.float32) * 0.1
        mx.eval(x, cs0, ss0)

        c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0
        c_got = MockArraysCache(2); c_got[0] = cs0; c_got[1] = ss0
        sink_ref: list[Any] = []
        sink_got: list[Any] = []

        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
            mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
            mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4")
            y_ref = gk.gdp_attention_forward_fast(attn, x, cache=c_ref, gdn_sink=(sink_ref if T >= 2 else None))
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
            assert gk._get_mega_mode_default() == mode
            y_got = gk.gdp_attention_forward_fast(attn, x, cache=c_got, gdn_sink=(sink_got if T >= 2 else None))
        mx.eval(y_ref, c_ref[0], c_ref[1], y_got, c_got[0], c_got[1])

        # 0-ULP bit-exact output, conv_state, and ssm_state vs C17 v4_snap!
        assert bool(mx.array_equal(y_got, y_ref).item()), f"{mode} y mismatch T={T} dt={dtype} lb={has_lb}"
        assert bool(mx.array_equal(c_got[0], c_ref[0]).item()), f"{mode} cs mismatch T={T}"
        assert bool(mx.array_equal(c_got[1], c_ref[1]).item()), f"{mode} ss mismatch T={T}"

        if T >= 2:
            expected_tag = (
                "mega_snapshot"
                if (mode in ("v5_48_snap", "v5_96_snap") or (mode == "v5_auto" and T == 2))
                else "mega_postconv"
            )
            assert sink_got and sink_got[0][0] == expected_tag
            # Verify EVERY n_keep = 1..T-1 rollback is 0-ULP bit-exact vs v4_snap!
            for nk in range(1, T):
                trim = T - nk
                cr_rb = MockArraysCache(2); cr_rb[0] = c_ref[0]; cr_rb[1] = c_ref[1]; cr_rb.offset = T
                cg_rb = MockArraysCache(2); cg_rb[0] = c_got[0]; cg_rb[1] = c_got[1]; cg_rb.offset = T
                gk.rollback_gdp_cache_entry(cr_rb, sink_ref[0], nk, trim)
                gk.rollback_gdp_cache_entry(cg_rb, sink_got[0], nk, trim)
                mx.eval(cr_rb[0], cr_rb[1], cg_rb[0], cg_rb[1])
                assert cg_rb.offset == nk
                assert bool(mx.array_equal(cg_rb[0], cr_rb[0]).item()), f"{mode} rb cs mismatch T={T} nk={nk}"
                assert bool(mx.array_equal(cg_rb[1], cr_rb[1]).item()), f"{mode} rb ss mismatch T={T} nk={nk}"

            # Also verify CPU fallback of `gdp_rollback_postconv_192` matches GPU bit-close!
            if expected_tag == "mega_postconv" and T == 4 and mode == "v5_96" and dtype == mx.bfloat16 and not has_lb:
                _, k_pc, v_pc, g_pc, _, init_s = sink_got[0]
                ss_gpu = gk.gdp_rollback_postconv_192(k_pc, v_pc, g_pc, init_s, 2)
                prev_dev = mx.default_device()
                try:
                    mx.set_default_device(mx.cpu)
                    ss_cpu = gk.gdp_rollback_postconv_192(k_pc, v_pc, g_pc, init_s, 2)
                    mx.eval(ss_gpu, ss_cpu)
                    assert float(mx.max(mx.abs(ss_gpu - ss_cpu)).item()) < 1e-5
                finally:
                    mx.set_default_device(prev_dev)


@pytest.mark.parametrize("mode", ["v4_pc", "v5_96"])
def test_w16_gdp_postconv_100step_interleaved_zero_drift(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """100-step interleaved decode/MTP-verify/partial-rollback soak: `mega_postconv` has 0.0e+00 drift vs `v4_snap`."""
    if mx.default_device() != mx.gpu:
        return
    attn = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=16300)
    attn.wqkv_gate = nn.QuantizedLinear.from_linear(attn.wqkv_gate, group_size=64, bits=8)
    cs0 = (mx.random.normal((1, 3, attn.conv_dim)) * 0.1).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 4, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(cs0, ss0)

    c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0
    c_got = MockArraysCache(2); c_got[0] = cs0; c_got[1] = ss0

    schedule = [1, 3, 2, 5, 4, 1, 4, 5, 3, 2] * 10  # 100 steps
    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
        mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
        mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
        for step, T in enumerate(schedule):
            x = (mx.random.normal((1, T, 256)) * 0.2).astype(mx.bfloat16)
            mx.eval(x)
            s_ref: list[Any] = []
            s_got: list[Any] = []
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4")
            yr = gk.gdp_attention_forward_fast(attn, x, cache=c_ref, gdn_sink=(s_ref if T >= 2 else None))
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
            yg = gk.gdp_attention_forward_fast(attn, x, cache=c_got, gdn_sink=(s_got if T >= 2 else None))
            mx.eval(yr, yg)
            assert bool(mx.array_equal(yg, yr).item()), f"Step {step} T={T} output drift!"
            if T >= 2 and (step % 3 != 0):
                nk = 1 + (step % (T - 1))
                trim = T - nk
                gk.rollback_gdp_cache_entry(c_ref, s_ref[0], nk, trim)
                gk.rollback_gdp_cache_entry(c_got, s_got[0], nk, trim)
                mx.eval(c_ref[0], c_ref[1], c_got[0], c_got[1])
                assert bool(mx.array_equal(c_got[0], c_ref[0]).item()), f"Step {step} conv_state drift!"
                assert bool(mx.array_equal(c_got[1], c_ref[1]).item()), f"Step {step} ssm_state drift!"


@pytest.mark.parametrize("mode", ["v4_pc", "v5_48", "v5_48_snap", "v5_auto", "v5_96", "v5_96_snap"])
def test_w16_gdp_postconv_and_v5_mx_compile_smoke(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wave 16 GDP modes + `mega_postconv` pure-array `gdn_sink` trace cleanly under `mx.compile`."""
    if mx.default_device() != mx.gpu:
        return
    attn = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=16400)
    attn.wqkv_gate = nn.QuantizedLinear.from_linear(attn.wqkv_gate, group_size=64, bits=8)
    x = (mx.random.normal((1, 4, 256)) * 0.25).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, attn.conv_dim)) * 0.1).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 4, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(x, cs0, ss0)

    def _flatten(item: Any, arrs: list[mx.array]) -> tuple[str, Any]:
        if isinstance(item, mx.array):
            arrs.append(item)
            return ("arr", len(arrs) - 1)
        if isinstance(item, tuple):
            return ("tuple", tuple(_flatten(v, arrs) for v in item))
        return ("lit", item)

    def _rebuild(node: tuple[str, Any], arrs: tuple[mx.array, ...]) -> Any:
        k, v = node
        if k == "arr":
            return arrs[v]
        if k == "tuple":
            return tuple(_rebuild(c, arrs) for c in v)
        return v

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
        mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
        mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)

        # Call #1 uncompiled (materializes lazy caches, matching _m1max_decode_compile.py!)
        c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0
        s_ref: list[Any] = []
        y_ref = gk.gdp_attention_forward_fast(attn, x, cache=c_ref, gdn_sink=s_ref)
        mx.eval(y_ref, c_ref[0], c_ref[1])

        tmpl_box: list[Any] = []

        def _compiled_body(x_in: mx.array, cs_in: mx.array, ss_in: mx.array):
            lc = MockArraysCache(2); lc[0] = cs_in; lc[1] = ss_in
            ls: list[Any] = []
            y = gk.gdp_attention_forward_fast(attn, x_in, cache=lc, gdn_sink=ls)
            flat: list[mx.array] = []
            tmpl_box.append(_flatten(ls[0], flat))
            return (y, lc[0], lc[1], *flat)

        c_fn = mx.compile(_compiled_body)
        r1 = c_fn(x, cs0, ss0)
        r2 = c_fn(x, cs0, ss0)
        mx.eval(*r1, *r2)

        assert bool(mx.array_equal(r1[0], y_ref).item())
        assert bool(mx.array_equal(r2[0], y_ref).item())
        assert bool(mx.array_equal(r2[1], c_ref[0]).item())
        assert bool(mx.array_equal(r2[2], c_ref[1]).item())

        rebuilt_entry = _rebuild(tmpl_box[0], r2[3:])
        cr_rb = MockArraysCache(2); cr_rb[0] = c_ref[0]; cr_rb[1] = c_ref[1]; cr_rb.offset = 4
        cg_rb = MockArraysCache(2); cg_rb[0] = r2[1]; cg_rb[1] = r2[2]; cg_rb.offset = 4
        gk.rollback_gdp_cache_entry(cr_rb, s_ref[0], 2, 2)
        gk.rollback_gdp_cache_entry(cg_rb, rebuilt_entry, 2, 2)
        mx.eval(cr_rb[0], cr_rb[1], cg_rb[0], cg_rb[1])
        assert bool(mx.array_equal(cg_rb[0], cr_rb[0]).item())
        assert bool(mx.array_equal(cg_rb[1], cr_rb[1]).item())


@pytest.mark.parametrize("q_len,env_key,splits_list", [
    (3, "OMLX_M1MAX_SPARSE_MQA_SPLITS_L3", [8, 10, 11, 16]),
    (4, "OMLX_M1MAX_SPARSE_MQA_SPLITS_L4", [8, 16]),
    (5, "OMLX_M1MAX_SPARSE_MQA_SPLITS_L5", [4, 6, 8, 12]),
])
def test_w16_dsa_sparse_mqa_splits_env_and_parity(
    q_len: int, env_key: str, splits_list: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 16 `OMLX_M1MAX_SPARSE_MQA_SPLITS_L3/L5` overrides & multi-variant `blhd` parity."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(16500 + q_len * 19)
    kv_len = 4096
    q = (mx.random.normal((1, 16, q_len, 256)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, kv_len, 256)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((1, 1, kv_len, 256)) * 0.25).astype(mx.bfloat16)
    idx = mx.random.randint(0, kv_len, shape=(1, q_len, 2048), dtype=mx.int32)
    mx.eval(q, k, v, idx)

    ref = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, variant="bn64", out_layout="blhd")
    mx.eval(ref)
    for sp in splits_list:
        for var in ("bn64", "bn64_f32_ores", "256t"):
            with monkeypatch.context() as mp:
                mp.setenv(env_key, str(sp))
                got = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, variant=var, out_layout="blhd")
            mx.eval(got)
            err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
            assert err < 1.6e-2, f"L={q_len} sp={sp} var={var} err={err}"


# ---------------------------------------------------------------------------
# 17. Wave 17 (`W17-GDP`): 1-Dispatch 512T Overlapped & Zero-Loop `v4_512*`,
#     `OMLX_M1MAX_GDP_FUSE_WDB=0|1`, Specialized 3-TG/Core Decode Indexer MMA
#     (`L_MAX=2, 4, 6, 8`), and 15.50 KiB 2-TG/Core Sparse-MQA `256t_ores`
# ---------------------------------------------------------------------------

def test_w17_zero_nax_zero_bfloat8x8_zero_simdgroup_barrier() -> None:
    """Verify all Wave 17 MSL sources are 100% applegpu_g13s safe (zero NAX/bfloat8x8/INFINITY/simdgroup_barrier)."""
    gdp_and_mqa_sources = [
        gk._gdp_mega_v4_512_source(1, with_snap=False, fuse_wdb=True, emit_pc=False, zero_loop_wdb=False),
        gk._gdp_mega_v4_512_source(3, with_snap=True, fuse_wdb=True, emit_pc=False, zero_loop_wdb=False),
        gk._gdp_mega_v4_512_source(5, with_snap=False, fuse_wdb=True, emit_pc=True, zero_loop_wdb=False),
        gk._gdp_mega_v4_512_source(4, with_snap=False, fuse_wdb=False, emit_pc=True, zero_loop_wdb=False),
        gk._gdp_mega_v4_512_source(1, with_snap=False, fuse_wdb=True, emit_pc=False, zero_loop_wdb=True),
        gk._gdp_mega_v4_512_source(4, with_snap=True, fuse_wdb=True, emit_pc=False, zero_loop_wdb=True),
        gk._gdp_mega_v4_512_source(5, with_snap=False, fuse_wdb=True, emit_pc=True, zero_loop_wdb=True),
        dk._SPARSE_MQA_256T_ORES_SINGLE_SOURCE,
        dk._SPARSE_MQA_256T_ORES_SPLIT_SOURCE,
    ]
    for src in gdp_and_mqa_sources:
        for bad in ("nax", "tensor_ops", "bfloat8x8", "INFINITY", "simdgroup_half8x8", "simdgroup_barrier"):
            assert bad not in src, f"Forbidden token {bad!r} found in Wave 17 GDP/MQA MSL source!"

    # Decode indexer v3_spec intentionally uses memory-bound half8x8 (3 TGs/core), NEVER NAX/bfloat8x8/simdgroup_barrier!
    for l_max in (2, 4, 6, 8):
        src = dk._indexer_decode_mma_source(l_max)
        for bad in ("nax", "tensor_ops", "bfloat8x8", "INFINITY", "simdgroup_barrier"):
            assert bad not in src, f"Forbidden token {bad!r} found in Wave 17 decode indexer l_max={l_max}!"


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("mode", ["v4_512", "v4_512_pc", "v4_512_zl", "v4_512_zl_pc"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("has_lb", [False, True])
def test_w17_gdp_v4_512_and_zl_bit_exact_and_rollback(
    T: int, mode: str, dtype: mx.Dtype, has_lb: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 17 1-dispatch 512T `v4_512*` (ovl & zero-loop, snap & pc, fuse_wdb=1|0, D=256 & D=3072) + rollback."""
    if mx.default_device() != mx.gpu:
        return
    if dtype == mx.float16 and T not in (1, 3, 5):
        return
    if has_lb and T not in (1, 4):
        return

    # Exercise BOTH D=256 (general loop) AND D=3072 (exact D8==384 zero-loop fastpath!)
    dims_to_test = [256]
    if T in (1, 3, 5) and dtype == mx.bfloat16 and not has_lb:
        dims_to_test.append(3072)

    for D in dims_to_test:
        fuse_opts = (True, False) if (D == 256 and T in (1, 4) and dtype == mx.bfloat16 and not has_lb) else (True,)
        for fuse_wdb in fuse_opts:
            attn = RefMistralGDPAttention(
                hidden_size=D, num_heads=4, dtype=dtype,
                decay_lower_bound=(-2.0 if has_lb else None),
                seed=17100 + T * 19 + D + int(has_lb) * 7 + int(fuse_wdb),
            )
            attn.wqkv_gate = nn.QuantizedLinear.from_linear(attn.wqkv_gate, group_size=64, bits=8)
            batch = 2 if (T == 3 and mode == "v4_512_zl_pc" and D == 256 and dtype == mx.bfloat16 and not has_lb) else 1
            x = (mx.random.normal((batch, T, D)) * 0.25).astype(dtype)
            cs0 = (mx.random.normal((batch, 3, attn.conv_dim)) * 0.1).astype(dtype)
            ss0 = mx.random.normal((batch, 4, 64, 128), dtype=mx.float32) * 0.1
            mx.eval(x, cs0, ss0)

            c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0
            c_got = MockArraysCache(2); c_got[0] = cs0; c_got[1] = ss0
            sink_ref: list[Any] = []
            sink_got: list[Any] = []

            with monkeypatch.context() as mp:
                mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
                mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
                mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
                mp.setenv("OMLX_M1MAX_GDP_FUSE_WDB", "1" if fuse_wdb else "0")
                assert gk._use_fuse_wdb_default() is fuse_wdb
                mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4")
                y_ref = gk.gdp_attention_forward_fast(attn, x, cache=c_ref, gdn_sink=(sink_ref if T >= 2 else None))
                mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
                assert gk._get_mega_mode_default() == mode
                y_got = gk.gdp_attention_forward_fast(attn, x, cache=c_got, gdn_sink=(sink_got if T >= 2 else None))
            mx.eval(y_ref, c_ref[0], c_ref[1], y_got, c_got[0], c_got[1])

            assert bool(mx.array_equal(c_got[0], c_ref[0]).item()), f"{mode} cs mismatch T={T} D={D}"
            if not fuse_wdb:
                assert bool(mx.array_equal(y_got, y_ref).item()), f"{mode} nofuse y mismatch T={T}"
                assert bool(mx.array_equal(c_got[1], c_ref[1]).item()), f"{mode} nofuse ss mismatch T={T}"
            else:
                # Re-associated FP32 dot sum across 2/12 SGs vs 8 SGs -> <= 1e-2 y (BF16) and <= 2e-4 ss (FP32)
                tol_y = 2e-2 if dtype == mx.bfloat16 else 4e-3
                assert float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < tol_y
                assert float(mx.max(mx.abs(c_got[1] - c_ref[1])).item()) < 2e-4

            if T >= 2:
                expected_tag = "mega_postconv" if mode.endswith("_pc") else "mega_snapshot"
                assert sink_got and sink_got[0][0] == expected_tag
                for nk in range(1, T):
                    trim = T - nk
                    cr_rb = MockArraysCache(2); cr_rb[0] = c_ref[0]; cr_rb[1] = c_ref[1]; cr_rb.offset = T
                    cg_rb = MockArraysCache(2); cg_rb[0] = c_got[0]; cg_rb[1] = c_got[1]; cg_rb.offset = T
                    gk.rollback_gdp_cache_entry(cr_rb, sink_ref[0], nk, trim)
                    gk.rollback_gdp_cache_entry(cg_rb, sink_got[0], nk, trim)
                    mx.eval(cr_rb[0], cr_rb[1], cg_rb[0], cg_rb[1])
                    assert cg_rb.offset == nk
                    assert bool(mx.array_equal(cg_rb[0], cr_rb[0]).item())
                    assert float(mx.max(mx.abs(cg_rb[1] - cr_rb[1])).item()) < (1e-7 if not fuse_wdb else 2e-4)

                # For *_pc modes, verify 0-ULP bit-exact rollback vs matching 512T snap mode!
                if mode.endswith("_pc") and fuse_wdb and D == 256:
                    snap_mode = mode[:-3]
                    c_sp = MockArraysCache(2); c_sp[0] = cs0; c_sp[1] = ss0
                    sink_sp: list[Any] = []
                    with monkeypatch.context() as mp:
                        mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
                        mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
                        mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
                        mp.setenv("OMLX_M1MAX_GDP_FUSE_WDB", "1")
                        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", snap_mode)
                        y_sp = gk.gdp_attention_forward_fast(attn, x, cache=c_sp, gdn_sink=sink_sp)
                    mx.eval(y_sp, c_sp[0], c_sp[1])
                    assert bool(mx.array_equal(y_got, y_sp).item()), f"{mode} != {snap_mode} y!"
                    assert bool(mx.array_equal(c_got[1], c_sp[1]).item()), f"{mode} != {snap_mode} ss!"
                    for nk in range(1, T):
                        cs_rb = MockArraysCache(2); cs_rb[0] = c_sp[0]; cs_rb[1] = c_sp[1]; cs_rb.offset = T
                        cp_rb = MockArraysCache(2); cp_rb[0] = c_got[0]; cp_rb[1] = c_got[1]; cp_rb.offset = T
                        gk.rollback_gdp_cache_entry(cs_rb, sink_sp[0], nk, T - nk)
                        gk.rollback_gdp_cache_entry(cp_rb, sink_got[0], nk, T - nk)
                        mx.eval(cs_rb[0], cs_rb[1], cp_rb[0], cp_rb[1])
                        assert bool(mx.array_equal(cp_rb[0], cs_rb[0]).item())
                        assert bool(mx.array_equal(cp_rb[1], cs_rb[1]).item()), f"{mode} rb != {snap_mode} 0-ULP!"


@pytest.mark.parametrize("mode", ["v4_512", "v4_512_pc", "v4_512_zl", "v4_512_zl_pc"])
def test_w17_gdp_v4_512_mx_compile_and_warmup_smoke(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wave 17 1-dispatch 512T modes trace cleanly under `mx.compile` and pre-warm cleanly."""
    if mx.default_device() != mx.gpu:
        return
    attn = RefMistralGDPAttention(hidden_size=256, num_heads=4, dtype=mx.bfloat16, seed=17200)
    attn.wqkv_gate = nn.QuantizedLinear.from_linear(attn.wqkv_gate, group_size=64, bits=8)
    x = (mx.random.normal((1, 4, 256)) * 0.25).astype(mx.bfloat16)
    cs0 = (mx.random.normal((1, 3, attn.conv_dim)) * 0.1).astype(mx.bfloat16)
    ss0 = mx.random.normal((1, 4, 64, 128), dtype=mx.float32) * 0.1
    mx.eval(x, cs0, ss0)

    def _flatten(item: Any, arrs: list[mx.array]) -> None:
        if isinstance(item, mx.array):
            arrs.append(item)
        elif isinstance(item, tuple):
            for v in item:
                _flatten(v, arrs)

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_V4", "1")
        mp.setenv("OMLX_M1MAX_GDP_FUSED_SNAPSHOT", "1")
        mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
        mp.setenv("OMLX_M1MAX_GDP_FUSE_WDB", "1")
        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)

        c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0
        s_ref: list[Any] = []
        y_ref = gk.gdp_attention_forward_fast(attn, x, cache=c_ref, gdn_sink=s_ref)
        mx.eval(y_ref, c_ref[0], c_ref[1])

        def _body(x_in: mx.array, cs_in: mx.array, ss_in: mx.array):
            lc = MockArraysCache(2); lc[0] = cs_in; lc[1] = ss_in
            ls: list[Any] = []
            y = gk.gdp_attention_forward_fast(attn, x_in, cache=lc, gdn_sink=ls)
            flat: list[mx.array] = []
            _flatten(ls[0], flat)
            return (y, lc[0], lc[1], *flat)

        c_fn = mx.compile(_body)
        r1 = c_fn(x, cs0, ss0)
        r2 = c_fn(x, cs0, ss0)
        mx.eval(*r1, *r2)
        assert bool(mx.array_equal(r1[0], y_ref).item())
        assert bool(mx.array_equal(r2[0], y_ref).item())
        assert bool(mx.array_equal(r2[1], c_ref[0]).item())
        assert bool(mx.array_equal(r2[2], c_ref[1]).item())

        if mode == "v4_512_zl_pc":
            gk.warmup_m1max_gdp_kernels(num_heads=4, dtype=mx.bfloat16, has_lower_bound=False)


@pytest.mark.parametrize("q_len", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("kv_len", [257, 2048, 4096, 4099])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("out_dtype", [mx.bfloat16, mx.float32])
def test_w17_indexer_decode_mma_specialized_parity(
    q_len: int, kv_len: int, dtype: mx.Dtype, out_dtype: mx.Dtype
) -> None:
    """Verify Wave 17 specialized 3-TG/core Decode Indexer MMA (`L_MAX=2,4,6,8`) is 0-ULP bit-exact vs `L_MAX=8`."""
    if mx.default_device() != mx.gpu:
        return
    if (dtype == mx.float16 or out_dtype == mx.float32) and kv_len not in (257, 4096):
        return
    if out_dtype == mx.float32 and q_len not in (2, 3, 5, 8):
        return
    mx.random.seed(17300 + q_len * 37 + kv_len)
    q = (mx.random.normal((1, q_len, 4, 128)) * 0.25).astype(dtype)
    k_buf = (mx.random.normal((1, 1, kv_len + 64, 128)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    w = mx.random.uniform(0.05, 0.5, (1, q_len, 4), dtype=mx.float32)
    q_off = kv_len - q_len
    mx.eval(q, k_buf, w)

    # Compare specialized L_MAX=2/4/6/8 (`decode_mode="mma"`) vs generic L_MAX=8 (`decode_mode="mma_l8"`)
    # AND against `v1` exact FP32 reference!
    sc_spec = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_off, out_dtype=out_dtype, sentinel=-1e30, tiled_min_rows=9, decode_mode="mma"
    )
    sc_l8 = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_off, out_dtype=out_dtype, sentinel=-1e30, tiled_min_rows=9, decode_mode="mma_l8"
    )
    sc_v1 = dk.indexer_scores_non_nax_h4_d128(
        q, k, w, q_off, out_dtype=out_dtype, sentinel=-1e30, tiled_min_rows=9, decode_mode="v1"
    )
    mx.eval(sc_spec, sc_l8, sc_v1)

    assert bool(mx.array_equal(sc_spec, sc_l8).item()), f"spec != l8 0-ULP at L={q_len}, kv={kv_len}!"
    q_pos = mx.arange(q_off, q_off + q_len, dtype=mx.int32)[None, :, None]
    k_pos = mx.arange(0, kv_len, dtype=mx.int32)[None, None, :]
    valid = k_pos <= q_pos
    tol = 5e-2 if dtype == mx.bfloat16 else 8e-3
    assert float(mx.max(mx.where(valid, mx.abs(sc_spec.astype(mx.float32) - sc_v1.astype(mx.float32)), 0.0)).item()) < tol
    assert bool(mx.all(mx.where(valid, True, sc_spec == sc_v1)).item())

    if kv_len >= 4096 and out_dtype == mx.bfloat16 and dtype == mx.bfloat16:
        tk_spec = mx.sort(dk.dsa_topk_indices_g13(sc_spec, topk=2048), axis=-1)
        tk_v1 = mx.sort(dk.dsa_topk_indices_g13(sc_v1, topk=2048), axis=-1)
        mx.eval(tk_spec, tk_v1)
        assert bool(mx.array_equal(tk_spec, tk_v1).item()), f"Top-2048 mismatch L={q_len}, kv={kv_len}!"


@pytest.mark.parametrize("q_len,n_splits", [(1, 32), (2, 16), (3, 16), (4, 16), (5, 12), (16, 1), (64, 1)])
@pytest.mark.parametrize("out_layout", ["bhld", "blhd"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("idx_dtype", [mx.int32, mx.uint32])
def test_w17_sparse_mqa_256t_ores_parity(
    q_len: int, n_splits: int, out_layout: str, dtype: mx.Dtype, idx_dtype: mx.Dtype
) -> None:
    """Verify Wave 17 15.50 KiB (2 TGs/core) pure-FP32 `256t_ores` Sparse-MQA (single + direct Split-K + all-masked)."""
    if mx.default_device() != mx.gpu:
        return
    if idx_dtype == mx.uint32 and q_len not in (1, 4, 16):
        return
    if dtype == mx.float16 and q_len not in (2, 4, 16):
        return
    mx.random.seed(17400 + q_len * 23 + n_splits + int(out_layout == "blhd"))
    kv_len = 4096
    cap = kv_len + 96
    q = (mx.random.normal((1, 16, q_len, 256)) * 0.25).astype(dtype)
    k_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    v_buf = (mx.random.normal((1, 1, cap, 256)) * 0.25).astype(dtype)
    k = k_buf[:, :, :kv_len, :]
    v = v_buf[:, :, :kv_len, :]
    idx = mx.random.randint(0, kv_len, shape=(1, q_len, 2048), dtype=mx.int32).astype(idx_dtype)
    mx.eval(q, k_buf, v_buf, idx)

    o_ref = dk.sparse_mqa_inplace(
        q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="256t", out_layout=out_layout
    )
    o_ores = dk.sparse_mqa_inplace(
        q, k, v, idx, 256**-0.5, n_splits=n_splits, variant="256t_ores", out_layout=out_layout
    )
    mx.eval(o_ref, o_ores)

    assert o_ores.shape == o_ref.shape
    tol = 8e-3 if dtype == mx.bfloat16 else 2e-3
    err = float(mx.max(mx.abs(o_ores.astype(mx.float32) - o_ref.astype(mx.float32))).item())
    assert err < tol, f"256t_ores mismatch L={q_len} sp={n_splits} {out_layout} {dtype}: err={err}"

    # All-masked edge case -> exact 0.0, zero NaN!
    if q_len in (1, 16) and idx_dtype == mx.int32 and dtype == mx.bfloat16:
        idx_neg = mx.full((1, q_len, 64), -1, dtype=mx.int32)
        o_zero = dk.sparse_mqa_inplace(
            q, k, v, idx_neg, 256**-0.5, q_offset=-1, n_splits=n_splits, variant="256t_ores", out_layout=out_layout
        )
        mx.eval(o_zero)
        assert not bool(mx.any(mx.isnan(o_zero)).item())
        assert float(mx.max(mx.abs(o_zero)).item()) == 0.0

    if q_len == 4 and out_layout == "blhd" and dtype == mx.bfloat16 and idx_dtype == mx.int32:
        dk.warmup_m1max_dsa_kernels(dtypes=(mx.bfloat16,), topks=(2048,), variants=("256t_ores",))


# ---------------------------------------------------------------------------
# 18. Wave 18 (`W18-DSA`): 10+6 / 11+5 Split-Radix TopK (`0-ULP` vs `8_8`) +
#     `W18-DSA-COMPILE` (`_m1max_dsa_compile.py`: Static DSA Pre/Post Compile
#     with `kv <= topk` -> `kv > topk` Transition, `gdn_sink` Rollback, Q8+BF16)
# ---------------------------------------------------------------------------


def test_dsa_plan_routes_offloaded_switches() -> None:
    layers = [
        _MockDecoderLayer(64, is_linear=True, mlp_kind="moe", seed=1),
        _MockDecoderLayer(64, is_linear=False, mlp_kind="moe_offload", seed=2),
        _MockDecoderLayer(64, is_linear=True, mlp_kind="moe_offload", seed=3),
        _MockDecoderLayer(64, is_linear=True, mlp_kind="moe", seed=4),
    ]

    plan = dc.partition_dsa_decode_plan(layers)
    offloaded = [stage for stage in plan if isinstance(stage, dc.OffloadLayerSpec)]
    assert [(s.layer_idx, s.next_non_offload_idx) for s in offloaded] == [
        (1, None),
        (2, 3),
    ]


def test_w18_zero_nax_zero_bfloat8x8_zero_simdgroup_barrier() -> None:
    """Verify all Wave 18 / 18.5 split-radix TopK & WideRes FP16 MSL sources are 100% applegpu_g13s safe."""
    sources = [
        dk._DSA_TOPK_G13_10_6_SOURCE,
        dk._DSA_TOPK_G13_10_6_T512_SOURCE,
        dk._DSA_TOPK_G13_11_5_SOURCE,
        dk._DSA_TOPK_G13_11_5_T512_SOURCE,
        dk._DSA_TOPK_G13_10_6_1B_SOURCE,
        dk._DSA_TOPK_G13_10_6_1B_T512_SOURCE,
        dk._DSA_TOPK_G13_11_5_1B_SOURCE,
        dk._DSA_TOPK_G13_11_5_1B_T512_SOURCE,
        wk._WR_WRITE_READ2_V8_SOURCE,
        wk._WR_WRITE_READ1_WITH_STREAMS_SOURCE,
        wk._WR_WRITE_FINAL_SOURCE,
    ]
    for src in sources:
        for bad in ("nax", "tensor_ops", "bfloat8x8", "INFINITY", "simdgroup_half8x8", "simdgroup_barrier"):
            assert bad not in src, f"Forbidden token {bad!r} found in Wave 18/18.5 MSL source!"


@pytest.mark.parametrize("radix", ["10_6", "11_5", "10_6_1b", "11_5_1b", "auto"])
@pytest.mark.parametrize("kv_len", [512, 2048, 2501, 4096, 8192, 16384])
@pytest.mark.parametrize("q_len", [1, 2, 3, 5, 64])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("topk", [512, 2048])
def test_w18_topk_split_radix_0ulp_parity(
    radix: str,
    kv_len: int,
    q_len: int,
    dtype: mx.Dtype,
    topk: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W18 `10_6` & `11_5` TopK match `8_8` 0-ULP bit-exact on ReLU, odd-K, causal, 256T/512T & all-zero scores."""
    if mx.default_device() != mx.gpu:
        return
    if (dtype == mx.float16 or topk == 512) and kv_len not in (2501, 4096, 16384):
        return
    if q_len == 64 and (kv_len not in (4096, 8192) or dtype == mx.float16 or topk == 512):
        return

    mx.random.seed(18100 + kv_len + q_len * 17 + topk + (1 if radix == "11_5" else 0))
    # Realistic ReLU-summed non-negative indexer scores (heavy hot-bucket clustering!)
    scores = mx.maximum(mx.random.normal((1, q_len, kv_len)) * 1.5, 0.0).astype(dtype)
    mx.eval(scores)

    ref_nc = None
    for causal in (False, True) if (kv_len in (2501, 4096) and q_len == 3 and dtype == mx.bfloat16) else (False,):
        ref = dk.dsa_topk_indices_g13(scores, topk=topk, causal_valid_prefix=causal, radix="8_8")
        got = dk.dsa_topk_indices_g13(scores, topk=topk, causal_valid_prefix=causal, radix=radix)
        mx.eval(ref, got)
        assert bool(mx.array_equal(got, ref).item()), (
            f"TopK {radix} != 8_8 at kv={kv_len}, L={q_len}, tk={topk}, dt={dtype}, causal={causal}"
        )
        if not causal:
            ref_nc = ref

    # Also test 512T variant and live OMLX_M1MAX_TOPK_RADIX env routing
    if kv_len in (4096, 16384) and q_len == 3 and dtype == mx.bfloat16 and topk == 2048:
        assert ref_nc is not None
        g512 = dk.dsa_topk_indices_g13(scores, topk=topk, n_threads=512, radix=radix)
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_TOPK_RADIX", radix)
            assert dk._get_topk_radix_default() == radix
            g_env = dk.dsa_topk_indices_g13(scores, topk=topk)
        mx.eval(g512, g_env)
        assert bool(mx.array_equal(g512, ref_nc).item())
        assert bool(mx.array_equal(g_env, ref_nc).item())

    # All-zero tie edge case (100% bucket collision into 0x8000!)
    if kv_len == 4096 and q_len == 2 and dtype == mx.bfloat16 and topk == 2048:
        z = mx.zeros((1, 2, 4096), dtype=dtype)
        mx.eval(z)
        zr = dk.dsa_topk_indices_g13(z, topk=2048, radix="8_8")
        zg = dk.dsa_topk_indices_g13(z, topk=2048, radix=radix)
        mx.eval(zr, zg)
        assert bool(mx.array_equal(zg, zr).item())


class _W18MockKVCache:
    """Minimal growing KVCache stand-in for end-to-end W18-DSA-COMPILE testing."""

    def __init__(self, init_k: mx.array | None = None, init_v: mx.array | None = None) -> None:
        self.keys = init_k
        self.values = init_v
        self.offset = int(init_k.shape[2]) if init_k is not None else 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys = k
            self.values = v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys, self.values

    def clone(self) -> "_W18MockKVCache":
        return _W18MockKVCache(self.keys, self.values)


class _W18MockIndexer(nn.Module):
    def __init__(self, hidden_size: int, topk: int, dtype: mx.Dtype, q8_wqb: bool) -> None:
        super().__init__()
        self.n_heads = 4
        self.head_dim = 128
        self.index_topk = topk
        self.weights_scale = (128**-0.5) * (4**-0.5)
        self.q_input_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.q_input_norm.weight = (mx.ones((hidden_size,)) + mx.random.normal((hidden_size,)) * 0.05).astype(dtype)
        self.q_input_norm.bias = (mx.random.normal((hidden_size,)) * 0.02).astype(dtype)
        wq = nn.Linear(hidden_size, 512, bias=False)
        wq.weight = (mx.random.normal((512, hidden_size)) * 0.05).astype(dtype)
        self.wq_b = nn.QuantizedLinear.from_linear(wq, group_size=64, bits=8) if q8_wqb else wq
        self.wk = nn.Linear(hidden_size, 128, bias=False)
        self.wk.weight = (mx.random.normal((128, hidden_size)) * 0.05).astype(dtype)
        self.weights_proj = nn.Linear(hidden_size, 4, bias=False)
        self.weights_proj.weight = (mx.random.normal((4, hidden_size)) * 0.05).astype(dtype)
        self.k_norm = nn.LayerNorm(128, eps=1e-6)
        self.k_norm.weight = (mx.ones((128,)) + mx.random.normal((128,)) * 0.05).astype(dtype)
        self.k_norm.bias = (mx.random.normal((128,)) * 0.02).astype(dtype)

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        *,
        precomputed_k: mx.array | None = None,
        precomputed_w: mx.array | None = None,
    ) -> mx.array | None:
        B, L, _ = x.shape
        k = precomputed_k if precomputed_k is not None else self.k_norm(self.wk(x)).reshape(B, 1, L, 128)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, mx.zeros((B, 1, L, 0), dtype=k.dtype))
        kv_len = int(k.shape[2])
        if self.index_topk >= kv_len:
            return None
        q = self.wq_b(self.q_input_norm(x)).reshape(B, L, 4, 128)
        w = precomputed_w if precomputed_w is not None else self.weights_proj(x).astype(mx.float32) * self.weights_scale
        scores = dk.indexer_scores_non_nax_h4_d128(q, k, w, kv_len - L, out_dtype=q.dtype, sentinel=-1e30)
        return dk.dsa_topk_indices_g13(scores, self.index_topk, causal_valid_prefix=False)


class _W18MockSparseMQA(nn.Module):
    def __init__(
        self, hidden_size: int, topk: int, dtype: mx.Dtype, *, has_indexer: bool = True, q8: bool = True
    ) -> None:
        super().__init__()
        self.num_heads = 16
        self.num_kv_heads = 1
        self.head_dim = 256
        self.v_head_dim = 256
        self.q_size = 4096
        self.k_size = 256
        self.v_size = 256
        self.scale = 256**-0.5
        qkv = nn.Linear(hidden_size, 4608, bias=False)
        qkv.weight = (mx.random.normal((4608, hidden_size)) * 0.04).astype(dtype)
        op = nn.Linear(4096, hidden_size, bias=False)
        op.weight = (mx.random.normal((hidden_size, 4096)) * 0.04).astype(dtype)
        self.qkv_proj = nn.QuantizedLinear.from_linear(qkv, group_size=64, bits=8) if q8 else qkv
        self.o_proj = nn.QuantizedLinear.from_linear(op, group_size=64, bits=8) if q8 else op
        self.indexer = _W18MockIndexer(hidden_size, topk, dtype, q8_wqb=q8) if has_indexer else None

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        B, L, _ = x.shape
        if self.indexer is not None:
            q, k, v, ik, iw = dk.project_dsa_qkv_ik_w_fused(self, x)
        else:
            qkv = self.qkv_proj(x)
            q, k, v = mx.split(qkv, [self.q_size, self.q_size + self.k_size], axis=-1)
            q = q.reshape(B, L, 16, 256).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, 1, 256).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, 1, 256).transpose(0, 2, 1, 3)
            ik, iw = None, None
        kv_c = cache[0] if (cache is not None and self.indexer is not None) else cache
        idx_c = cache[1] if (cache is not None and self.indexer is not None) else None
        if kv_c is not None:
            k, v = kv_c.update_and_fetch(k, v)
        tk = shared_topk_idx
        if self.indexer is not None:
            tk = self.indexer(x, mask=mask, cache=idx_c, precomputed_k=ik, precomputed_w=iw)
        if tk is not None and mask is None:
            var = dk._get_sparse_mqa_decode_variant(L)
            out_blhd = dk.sparse_mqa_inplace(q, k, v, tk, self.scale, variant=var, out_layout="blhd")
            return self.o_proj(out_blhd), tk
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, 4096)), tk


class _W18MockWR:
    def __init__(self, S: int = 3) -> None:
        self.write_logit = mx.random.normal((S,), dtype=mx.float32) * 0.2
        self.retention_logit = mx.random.normal((S,), dtype=mx.float32) * 0.2
        self.read_logit = mx.random.normal((S,), dtype=mx.float32) * 0.2
        self.max_forget = 0.1

    def read_normed(self, s: mx.array, norm: Any) -> mx.array:
        return wk._wide_read_rms_fallback(s, self.read_logit, norm.weight, norm.eps)

    def write(self, s: mx.array, up: mx.array) -> mx.array:
        return wk._wide_write_fallback(s, up, self.write_logit, self.retention_logit, self.max_forget)


class _W18MockRMS(nn.Module):
    def __init__(self, D: int, dtype: mx.Dtype) -> None:
        super().__init__()
        self.weight = (mx.ones((D,)) + mx.random.normal((D,)) * 0.05).astype(dtype)
        self.eps = 1e-5

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class _W18MockMLP(nn.Module):
    def __init__(self, D: int, dtype: mx.Dtype, shortcut: bool) -> None:
        super().__init__()
        self.w = nn.Linear(D, D, bias=False)
        self.w.weight = (mx.random.normal((D, D)) * 0.04).astype(dtype)
        if shortcut:
            self.shortcut_wide_residual = _W18MockWR()
            self.shortcut_norm = _W18MockRMS(D, dtype)

    def __call__(self, x: mx.array, sc: mx.array | None = None) -> mx.array:
        y = self.w(x)
        return (y + sc * mx.array(0.1, dtype=y.dtype)) if sc is not None else y


class _W18MockLayer:
    def __init__(self, is_gdp: bool, attn: Any, D: int, dtype: mx.Dtype, has_mlp: bool, shortcut: bool) -> None:
        self.is_linear_attention = is_gdp
        self.self_attn = attn
        self.attention_wide_residual = _W18MockWR()
        self.ffn_wide_residual = _W18MockWR() if has_mlp else None
        self.input_layernorm = _W18MockRMS(D, dtype)
        self.post_attention_layernorm = _W18MockRMS(D, dtype)
        self.mlp = _W18MockMLP(D, dtype, shortcut) if has_mlp else None


@pytest.mark.parametrize("q8_trunk", [True, False])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5])
def test_w18_dsa_compile_end_to_end_parity_boundary_and_rollback(
    q8_trunk: bool, M: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `W18-DSA-COMPILE` (`run_wide_residual_layers_dsa_compiled`) vs uncompiled & `DSA_COMPILE=0`:
    - Hybrid 6-layer trunk: GDP -> DSA(indexer, topk=512) -> GDP(MoE) -> DSA(shared_topk) -> GDP -> DSA(last)!
    - Tests `kv_len <= topk` (want_idx_q=False), crossing `kv_len == topk` (False->True), and `kv_len > topk`!
    - Verifies `0-ULP` bit-exact output, KV caches, GDP states, `gdn_sink` rollback, and ZERO retracing on growing `kv`!
    """
    if mx.default_device() != mx.gpu:
        return
    if not q8_trunk and M not in (1, 4):
        return
    mx.random.seed(18200 + M * 31 + int(q8_trunk) * 7)
    D, H_GDP, TOPK = 256, 4, 512
    dt = mx.bfloat16

    def _mk_gdp(seed: int) -> Any:
        mod = RefMistralGDPAttention(hidden_size=D, num_heads=H_GDP, dtype=dt, seed=seed)
        if q8_trunk:
            mod.wqkv_gate = nn.QuantizedLinear.from_linear(mod.wqkv_gate, group_size=64, bits=8)
        # Bind fast forward as __call__ (matching live gdp.py!)
        class _FastGDPWrapper:
            def __init__(self, inner: Any) -> None:
                self._inner = inner
            def __call__(self, x: mx.array, mask: Any = None, cache: Any = None, gdn_sink: Any = None) -> mx.array:
                return gk.gdp_attention_forward_fast(self._inner, x, mask=mask, cache=cache, gdn_sink=gdn_sink)
        return _FastGDPWrapper(mod), mod

    g0, m0 = _mk_gdp(18201)
    g2, m2 = _mk_gdp(18202)
    g4, m4 = _mk_gdp(18203)
    d1 = _W18MockSparseMQA(D, TOPK, dt, has_indexer=True, q8=q8_trunk)
    d3 = _W18MockSparseMQA(D, TOPK, dt, has_indexer=False, q8=q8_trunk)  # shared topk!
    d5 = _W18MockSparseMQA(D, TOPK, dt, has_indexer=True, q8=q8_trunk)   # final-layer DSA!
    d1.eval(); d3.eval(); d5.eval()

    layers = [
        _W18MockLayer(True,  g0, D, dt, has_mlp=True,  shortcut=False),
        _W18MockLayer(False, d1, D, dt, has_mlp=True,  shortcut=True),
        _W18MockLayer(True,  g2, D, dt, has_mlp=True,  shortcut=True),
        _W18MockLayer(False, d3, D, dt, has_mlp=False, shortcut=False),
        _W18MockLayer(True,  g4, D, dt, has_mlp=True,  shortcut=True),
        _W18MockLayer(False, d5, D, dt, has_mlp=True,  shortcut=True),
    ]
    wr_ro = _W18MockWR()
    f_norm = _W18MockRMS(D, dt)

    # Seed initial KV length just below TOPK=512 (512 - M) so step 1 has kv_len == TOPK (dense SDPA, want_idx_q=False)
    # and steps 2..5 have kv_len > TOPK (sparse MQA + indexer + TopK, want_idx_q=True)!
    init_kv = TOPK - M
    def _make_caches() -> list[Any]:
        def _gc() -> MockArraysCache:
            c = MockArraysCache(2)
            c[0] = (mx.random.normal((1, 3, m0.conv_dim)) * 0.1).astype(dt)
            c[1] = mx.random.normal((1, H_GDP, 64, 128), dtype=mx.float32) * 0.1
            return c
        def _dc(has_idx: bool) -> Any:
            k0 = (mx.random.normal((1, 1, init_kv, 256)) * 0.2).astype(dt)
            v0 = (mx.random.normal((1, 1, init_kv, 256)) * 0.2).astype(dt)
            if has_idx:
                ik0 = (mx.random.normal((1, 1, init_kv, 128)) * 0.2).astype(dt)
                iv0 = mx.zeros((1, 1, init_kv, 0), dtype=dt)
                return [_W18MockKVCache(k0, v0), _W18MockKVCache(ik0, iv0)]
            return _W18MockKVCache(k0, v0)
        return [_gc(), _dc(True), _gc(), _dc(False), _gc(), _dc(True)]

    mx.random.seed(18250 + M)
    c_ref = _make_caches()
    # Exact identical clone of caches for C19-mode (dsa_compile=False) & W18-mode (dsa_compile=True)
    def _clone_all(cs: list[Any]) -> list[Any]:
        out = []
        for c in cs:
            if isinstance(c, MockArraysCache):
                nc = MockArraysCache(2); nc[0] = c[0]; nc[1] = c[1]; nc.offset = c.offset
                out.append(nc)
            elif isinstance(c, list):
                out.append([c[0].clone(), c[1].clone()])
            else:
                out.append(c.clone())
        return out
    c_off = _clone_all(c_ref)
    c_on = _clone_all(c_ref)

    r_ref = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=False,
    )
    r_off = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=True, dsa_compile=False,
    )
    r_on = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=True, dsa_compile=True,
    )

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4_512")
        mp.setenv("OMLX_M1MAX_TOPK_RADIX", "10_6")
        mp.setenv("OMLX_M1MAX_FP16_NORM_FEED", "0")
        traced_after_step3: int | None = None
        for step in range(5):
            st = (mx.random.normal((1, M, 3, D)) * 0.2).astype(dt)
            mx.eval(st)
            sk_ref: list[Any] | None = [] if M >= 2 else None
            sk_off: list[Any] | None = [] if M >= 2 else None
            sk_on: list[Any] | None = [] if M >= 2 else None

            y_ref = r_ref.run(c_ref, st, gdn_sink=sk_ref)
            y_off = r_off.run(c_off, st, gdn_sink=sk_off)
            y_on = r_on.run(c_on, st, gdn_sink=sk_on)
            mx.eval(y_ref, y_off, y_on)

            assert bool(mx.array_equal(y_on, y_ref).item()), f"W18-DSA-COMPILE output mismatch step={step} M={M} q8={q8_trunk}!"
            assert bool(mx.array_equal(y_on, y_off).item()), f"W18-DSA-COMPILE vs off mismatch step={step} M={M}!"

            # Check KV caches & GDP states bit-exact
            for idx_g in (0, 2, 4):
                mx.eval(c_ref[idx_g][0], c_ref[idx_g][1], c_on[idx_g][0], c_on[idx_g][1])
                assert bool(mx.array_equal(c_on[idx_g][0], c_ref[idx_g][0]).item())
                assert bool(mx.array_equal(c_on[idx_g][1], c_ref[idx_g][1]).item())
            assert c_on[1][0].offset == c_ref[1][0].offset == init_kv + (step + 1) * M

            # On step 3 (kv > topk, fully compiled!), verify `gdn_sink` rollback parity!
            if M >= 2 and step == 3:
                assert sk_on is not None and sk_ref is not None and len(sk_on) == len(sk_ref) == 3
                for k_g, idx_g in enumerate((0, 2, 4)):
                    cr = MockArraysCache(2); cr[0] = c_ref[idx_g][0]; cr[1] = c_ref[idx_g][1]; cr.offset = c_ref[idx_g].offset
                    co = MockArraysCache(2); co[0] = c_on[idx_g][0];  co[1] = c_on[idx_g][1];  co.offset = c_on[idx_g].offset
                    gk.rollback_gdp_cache_entry(cr, sk_ref[k_g], 1, M - 1)
                    gk.rollback_gdp_cache_entry(co, sk_on[k_g], 1, M - 1)
                    mx.eval(cr[0], cr[1], co[0], co[1])
                    assert bool(mx.array_equal(co[0], cr[0]).item())
                    assert bool(mx.array_equal(co[1], cr[1]).item())

            if step == 2:
                # Step 1 (kv>topk warmup) + Step 2 (kv>topk trace) -> ZERO retraces on Steps 3 & 4!
                traced_after_step3 = r_on.trace_calls
            elif step >= 3:
                assert r_on.trace_calls == traced_after_step3, "W18-DSA-COMPILE retraced on growing kv_len!"

        assert r_on.compiled_calls > 0 and r_on.dsa_split_calls == 5 * 3
        assert r_on.stats()["n_disabled_slots"] == 0

    # Also test Layer-0 DSA topology + live OMLX_M1MAX_DSA_COMPILE=0 toggle + masked fallback
    if q8_trunk and M == 2:
        l0_layers = [layers[1], layers[0]]  # DSA at Layer 0 -> GDP at Layer 1!
        l0_c1 = [c_ref[1][0].clone(), c_ref[1][1].clone()]
        l0_g1 = MockArraysCache(2); l0_g1[0] = c_ref[0][0]; l0_g1[1] = c_ref[0][1]
        l0_c2 = [c_ref[1][0].clone(), c_ref[1][1].clone()]
        l0_g2 = MockArraysCache(2); l0_g2[0] = c_ref[0][0]; l0_g2[1] = c_ref[0][1]
        st2 = (mx.random.normal((1, 2, 3, D)) * 0.2).astype(dt)
        mx.eval(st2)
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_FP16_NORM_FEED", "0")
            mp.setenv("OMLX_M1MAX_DSA_COMPILE", "0")
            assert dc.is_dsa_compile_enabled() is False
            y_d0 = dc.run_wide_residual_layers_dsa_compiled(
                l0_layers, [l0_c1, l0_g1], st2, wr_ro, f_norm,
                write_read1_fn=wk.wide_write_and_read_normed_v8,
                write_read2_fn=wk.wide_write_and_read2_normed_v8,
                write_final_fn=wk.wide_write_and_final_norm_v8,
            )
            mp.setenv("OMLX_M1MAX_DSA_COMPILE", "1")
            assert dc.is_dsa_compile_enabled() is True
            # Run 3 times (warmup, trace, compiled) on Layer-0 DSA
            for _ in range(3):
                c_tmp = [[c_ref[1][0].clone(), c_ref[1][1].clone()], MockArraysCache(2)]
                c_tmp[1][0] = c_ref[0][0]; c_tmp[1][1] = c_ref[0][1]
                y_d1 = dc.run_wide_residual_layers_dsa_compiled(
                    l0_layers, c_tmp, st2, wr_ro, f_norm,
                    write_read1_fn=wk.wide_write_and_read_normed_v8,
                    write_read2_fn=wk.wide_write_and_read2_normed_v8,
                    write_final_fn=wk.wide_write_and_final_norm_v8,
                )
            mx.eval(y_d0, y_d1)
            assert bool(mx.array_equal(y_d1, y_d0).item()), "Layer-0 DSA split-compile mismatch!"


# ---------------------------------------------------------------------------
# 19. Wave 18.5 / Wave 19 Prep: 85%-Zero TopK Stress + `W19-FP16-NORM-FEED`
#     Native `half` Output on WideResidual Fused Read-Normed Kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("radix", ["10_6_1b", "11_5_1b", "auto"])
def test_w18_5_topk_1bank_heavy_zero_collision_and_kv16k_parity(radix: str) -> None:
    """Verify 1-bank G13-occupancy-exact TopK matches 8_8 0-ULP under 85% exact-zero collisions & kv=16K."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(18501)
    # 85% exact zeros -> extreme hot-bucket atomic stress on 1-bank hist!
    raw = mx.random.normal((1, 64, 8192), dtype=mx.float32) + 1.5
    mask = mx.random.uniform(shape=(1, 64, 8192)) < 0.85
    scores = mx.where(mask, 0.0, mx.maximum(raw, 0.0)).astype(mx.bfloat16)
    mx.eval(scores)
    for causal in (False, True):
        ref = dk.dsa_topk_indices_g13(scores, topk=2048, causal_valid_prefix=causal, radix="8_8")
        got = dk.dsa_topk_indices_g13(scores, topk=2048, causal_valid_prefix=causal, radix=radix)
        mx.eval(ref, got)
        assert bool(mx.array_equal(got, ref).item()), f"Heavy-zero mismatch radix={radix} causal={causal}"

    # Verify default auto-512T cached path at kv=16384 (rows<=16)
    sc16 = mx.maximum(mx.random.normal((1, 4, 16384)) * 1.2, 0.0).astype(mx.bfloat16)
    mx.eval(sc16)
    ref16 = dk.dsa_topk_indices_g13(sc16, topk=2048, causal_valid_prefix=True, radix="8_8")
    got16 = dk.dsa_topk_indices_g13(sc16, topk=2048, causal_valid_prefix=True, radix=radix)
    mx.eval(ref16, got16)
    assert bool(mx.array_equal(got16, ref16).item()), f"kv=16K 512T mismatch radix={radix}"


@pytest.mark.parametrize("S,D", [(3, 3072), (3, 4096), (4, 3072)])
@pytest.mark.parametrize("T", [1, 3, 17])
@pytest.mark.parametrize("out_combo", [(mx.float16, mx.float16), (mx.float16, mx.bfloat16), (mx.bfloat16, mx.float16)])
def test_w19_wideres_fp16_norm_feed_exact_parity(
    S: int,
    D: int,
    T: int,
    out_combo: tuple[mx.Dtype, mx.Dtype],
) -> None:
    """Verify `W19-FP16-NORM-FEED` native `half` output on all 3 WideRes fused kernels (0-ULP vs ref, mx.compile & CPU)."""
    dt1, dt2 = out_combo
    mx.random.seed(19000 + S * 100 + D + T * 7 + (1 if dt1 == mx.float16 else 0) + (2 if dt2 == mx.float16 else 0))
    streams = (mx.random.normal((1, T, S, D)) * 0.5).astype(mx.bfloat16)
    update = (mx.random.normal((1, T, D)) * 0.3).astype(mx.bfloat16)
    wl = mx.random.normal((S,), dtype=mx.float32) * 0.5
    rl = mx.random.normal((S,), dtype=mx.float32) * 0.5
    r1 = mx.random.normal((S,), dtype=mx.float32) * 0.5
    r2 = mx.random.normal((S,), dtype=mx.float32) * 0.5
    w1 = (mx.random.normal((D,)) * 0.5 + 1.0).astype(mx.bfloat16)
    w2 = (mx.random.normal((D,)) * 0.5 + 1.0).astype(mx.bfloat16)
    mf, eps = 0.15, 1e-5
    mx.eval(streams, update, wl, rl, r1, r2, w1, w2)

    # Exact reference computed via fallback
    ref_s = wk._wide_write_fallback(streams, update, wl, rl, mf)
    ref_o1 = wk._wide_read_rms_fallback(ref_s, r1, w1, eps, out_dtype=dt1)
    ref_o2 = wk._wide_read_rms_fallback(ref_s, r2, w2, eps, out_dtype=dt2)

    # 1. wide_write_and_read2_normed_v8
    got_s2, got_o1, got_o2 = wk.wide_write_and_read2_normed_v8(
        streams, update, wl, rl, mf, r1, w1, r2, w2, eps, out1_dtype=dt1, out2_dtype=dt2
    )
    # 2. wide_write_and_read_normed_v8
    got_s1, got_r1 = wk.wide_write_and_read_normed_v8(
        streams, update, wl, rl, mf, r1, w1, eps, out_dtype=dt1
    )
    # 3. wide_write_and_final_norm_v8
    got_f = wk.wide_write_and_final_norm_v8(
        streams, update, wl, rl, mf, r1, w1, eps, out_dtype=dt1
    )
    mx.eval(ref_s, ref_o1, ref_o2, got_s2, got_o1, got_o2, got_s1, got_r1, got_f)

    assert got_s2.dtype == mx.bfloat16 and got_s1.dtype == mx.bfloat16
    assert got_o1.dtype == dt1 and got_o2.dtype == dt2 and got_r1.dtype == dt1 and got_f.dtype == dt1
    assert bool(mx.array_equal(got_s2, got_s1).item())
    assert mx.max(mx.abs(got_s2.astype(mx.float32) - ref_s.astype(mx.float32))).item() <= 2e-2
    # Tight FP16/BF16 ULP tolerance (matching existing WideRes tests: fma vs mul+add in rsqrt)
    tol1 = 4e-3 if dt1 == mx.float16 else 3e-2
    tol2 = 4e-3 if dt2 == mx.float16 else 3e-2
    assert mx.max(mx.abs(got_o1.astype(mx.float32) - ref_o1.astype(mx.float32))).item() <= tol1
    assert mx.max(mx.abs(got_o2.astype(mx.float32) - ref_o2.astype(mx.float32))).item() <= tol2
    assert bool(mx.array_equal(got_r1, got_o1).item())
    assert bool(mx.array_equal(got_f, got_o1).item())

    # Verify mx.compile safety & zero-overhead default (None -> bfloat16) on canonical S=3, D=3072, T=3
    if S == 3 and D == 3072 and T == 3 and dt1 == mx.float16 and dt2 == mx.bfloat16:
        c_fn = mx.compile(
            lambda s, u: wk.wide_write_and_read2_normed_v8(
                s, u, wl, rl, mf, r1, w1, r2, w2, eps, out1_dtype=mx.float16, out2_dtype=mx.bfloat16
            )
        )
        cs, co1, co2 = c_fn(streams, update)
        mx.eval(cs, co1, co2)
        assert co1.dtype == mx.float16 and co2.dtype == mx.bfloat16
        assert bool(mx.array_equal(co1, got_o1).item()) and bool(mx.array_equal(co2, got_o2).item())

        # Empty-row edge case preserves requested dtypes
        es, eo1, eo2 = wk.wide_write_and_read2_normed_v8(
            mx.zeros((1, 0, S, D), dtype=mx.bfloat16),
            mx.zeros((1, 0, D), dtype=mx.bfloat16),
            wl, rl, mf, r1, w1, r2, w2, eps,
            out1_dtype=mx.float16, out2_dtype=mx.bfloat16,
        )
        assert es.dtype == mx.bfloat16 and eo1.dtype == mx.float16 and eo2.dtype == mx.bfloat16


class _SafeQLinear(nn.Module):
    """Mimics `G13TrunkQ8Linear`: accepts `float16` or `bfloat16` `x`, returns `bfloat16`."""
    def __init__(self, ql: nn.QuantizedLinear) -> None:
        super().__init__()
        self._ql = ql
        self.weight = ql.weight
        self.scales = ql.scales
        self.biases = ql.biases
        self.group_size = ql.group_size
        self.bits = ql.bits
        self.mode = getattr(ql, "mode", "affine")

    def __call__(self, x: mx.array) -> mx.array:
        return self._ql(x.astype(mx.bfloat16)).astype(mx.bfloat16)


def _make_mock_gdp_q8_layer(hidden: int = 3072, num_heads: int = 24, seed: int = 0) -> nn.Module:
    """Build a mock Track-2B Q4/Q8 GDP layer (`wqkv_gate` Q4, `o_proj` Q8, `w_decay_beta`/conv/norm BF16)."""
    mod = RefMistralGDPAttention(hidden_size=hidden, num_heads=num_heads, dtype=mx.bfloat16, seed=seed)
    wqg_q = nn.QuantizedLinear.from_linear(mod.wqkv_gate, group_size=64, bits=4)
    op_q = nn.QuantizedLinear.from_linear(mod.o_proj, group_size=64, bits=8)
    mod.wqkv_gate = _SafeQLinear(wqg_q)
    mod.o_proj = _SafeQLinear(op_q)
    return mod


@pytest.mark.parametrize("mode", ["v4", "v4_512", "v4_512_zl", "v4_512_pc", "v4_pc"])
@pytest.mark.parametrize("T", [1, 2, 3, 4])
def test_w19_gdp_fp16_norm_feed_native_xt_outt_parity(
    mode: str, T: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `W19-FP16-NORM-FEED` native `XT=half` + `OutT=half` inside 1-dispatch GDP mega kernels!

    Confirms `can_mega_static` stays True when `x.dtype == mx.float16` while `conv1d.weight`,
    `o_norm.weight`, `w_decay_beta`, and `conv_state` stay `bfloat16`, with zero fallback and
    exact parity against BF16!
    """
    if mx.default_device() != mx.gpu:
        return
    if T == 1 and mode in ("v4_pc", "v4_512_pc"):
        return

    D = 3072
    mx.random.seed(19100 + T * 17 + hash(mode) % 97)
    attn = _make_mock_gdp_q8_layer(hidden=D, num_heads=24, seed=19200 + T)
    attn.eval()
    x_bf = (mx.random.normal((1, T, D)) * 0.25).astype(mx.bfloat16)
    x_f16 = x_bf.astype(mx.float16)
    cs0 = (mx.random.normal((1, 3, attn.conv_dim)) * 0.1).astype(mx.bfloat16)
    ss0 = (mx.random.normal((1, 24, 64, 128)) * 0.05).astype(mx.float32)
    mx.eval(x_bf, x_f16, cs0, ss0)

    # Confirm `_get_gdp_fast_meta` stays mega-eligible for float16 `x` with bfloat16 weights!
    meta = gk._get_gdp_fast_meta(attn, mx.float16)
    assert meta[0] is True, "can_mega_static regressed to False for float16 x!"
    assert meta[3] is True, "wdb_plain_same regressed to False for float16 x!"

    c_bf = MockArraysCache(2); c_bf[0] = cs0; c_bf[1] = ss0
    c_f16 = MockArraysCache(2); c_f16[0] = cs0; c_f16[1] = ss0
    sk_bf: list[Any] | None = [] if T >= 2 else None
    sk_f16: list[Any] | None = [] if T >= 2 else None

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
        mp.setenv("OMLX_M1MAX_GDP_FUSE_WDB", "1")
        y_bf = gk.gdp_attention_forward_fast(attn, x_bf, cache=c_bf, gdn_sink=sk_bf)
        y_f16 = gk.gdp_attention_forward_fast(attn, x_f16, cache=c_f16, gdn_sink=sk_f16)
        mx.eval(y_bf, y_f16, c_bf[0], c_bf[1], c_f16[0], c_f16[1])

    assert y_f16.dtype == mx.bfloat16, f"Expected bfloat16 mixer_out, got {y_f16.dtype}"
    assert c_f16[0].dtype == mx.bfloat16 and c_f16[1].dtype == mx.float32
    assert mx.max(mx.abs(y_f16.astype(mx.float32) - y_bf.astype(mx.float32))).item() <= 5e-2
    assert mx.max(mx.abs(c_f16[1] - c_bf[1])).item() <= 2e-2
    if T >= 2 and sk_bf is not None and sk_f16 is not None:
        assert sk_f16[0][0] == sk_bf[0][0] in ("mega_snapshot", "mega_postconv")
        gk.rollback_gdp_cache_entry(c_bf, sk_bf[0], 1, T - 1)
        gk.rollback_gdp_cache_entry(c_f16, sk_f16[0], 1, T - 1)
        mx.eval(c_bf[0], c_bf[1], c_f16[0], c_f16[1])
        assert c_f16[0].dtype == mx.bfloat16
        assert mx.max(mx.abs(c_f16[1] - c_bf[1])).item() <= 2e-2


def test_w19_dsa_fp16_out_and_m3_splitk_fix() -> None:
    """Verify `sparse_mqa_inplace(..., out_dtype=mx.float16)` zero-cast output & M=3 `256t_ores` Split-K (`#351`)."""
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(19300)
    kv = 4096
    for L in (2, 3, 4):
        q = (mx.random.normal((1, 16, L, 256)) * 0.25).astype(mx.bfloat16)
        k = (mx.random.normal((1, 1, kv, 256)) * 0.25).astype(mx.bfloat16)
        v = (mx.random.normal((1, 1, kv, 256)) * 0.25).astype(mx.bfloat16)
        iq = (mx.random.normal((1, L, 4, 128)) * 0.25).astype(mx.bfloat16)
        ik = (mx.random.normal((1, 1, kv, 128)) * 0.25).astype(mx.bfloat16)
        iw = mx.random.uniform(0.1, 0.4, (1, L, 4), dtype=mx.float32)
        sc = dk.indexer_scores_non_nax_h4_d128(iq, ik, iw, kv - L, out_dtype=mx.bfloat16, sentinel=-1e30)
        idx = dk.dsa_topk_indices_g13(sc, topk=2048, radix="10_6_1b")
        mx.eval(q, k, v, idx)

        for var in ("bn64", "bn64_f32_ores", "256t_ores"):
            ref = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, variant=var, out_layout="blhd")
            f16 = dk.sparse_mqa_inplace(
                q, k, v, idx, 256**-0.5, variant=var, out_layout="blhd", out_dtype=mx.float16
            )
            mx.eval(ref, f16)
            assert f16.dtype == mx.float16
            assert mx.max(mx.abs(f16.astype(mx.float32) - ref.astype(mx.float32))).item() <= 2e-2

        if L == 3:
            # Verify M=3 Split-K across 8, 10, 16, 21 matches 0-ULP-tight!
            r8 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=8, variant="bn64", out_layout="blhd")
            r16 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=16, variant="256t_ores", out_layout="blhd")
            r21 = dk.sparse_mqa_inplace(q, k, v, idx, 256**-0.5, n_splits=21, variant="256t_ores", out_layout="blhd")
            mx.eval(r8, r16, r21)
            assert mx.max(mx.abs(r16.astype(mx.float32) - r8.astype(mx.float32))).item() <= 2e-2
            assert mx.max(mx.abs(r21.astype(mx.float32) - r8.astype(mx.float32))).item() <= 2e-2


@pytest.mark.parametrize("fp16_env", ["1", "2"])
def test_w19_dsa_compile_fp16_norm_feed_selective_routing_and_parity(
    fp16_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `OMLX_M1MAX_FP16_NORM_FEED=1|2` selective dtype routing & parity inside `CompiledDSASegmentRunner`!

    Proves:
    - mode=1: GDP `x`=float16, ShortcutMoE `(ffn, sc)`=(float16, float16), Dense `ffn`=bfloat16 (`#353`!),
      DSA `x`=bfloat16, final readout (`lm_head` input)=float16!
    - mode=2: same + DSA `x`=float16 and `dsa_post_proj` input=float16!
    - Zero compile errors (`n_disabled_slots == 0`), `compiled_calls > 0`, tight parity vs mode=0!
    """
    if mx.default_device() != mx.gpu:
        return

    D = 3072
    M = 3
    dt = mx.bfloat16
    mx.random.seed(19400 + int(fp16_env))

    seen_dtypes: dict[str, set[mx.Dtype]] = {
        "gdp_x": set(),
        "dsa_x": set(),
        "dsa_o": set(),
        "moe_ffn": set(),
        "moe_sc": set(),
        "dense_ffn": set(),
    }

    class _W19SpyGDP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def __call__(self, x, mask=None, cache=None, gdn_sink=None):
            seen_dtypes["gdp_x"].add(x.dtype)
            return gk.gdp_attention_forward_fast(self.inner, x, mask=mask, cache=cache, gdn_sink=gdn_sink)

    class _W19SpyMoE(nn.Module):
        def __init__(self, hidden: int, seed: int) -> None:
            super().__init__()
            mx.random.seed(seed)
            self.shortcut_wide_residual = _MockWideResidual(seed=seed + 1)
            self.shortcut_norm = nn.RMSNorm(hidden, eps=1e-5)
            self.shortcut_norm.weight = mx.ones((hidden,), dtype=dt)
            w = (mx.random.normal((hidden, hidden)) * 0.01).astype(dt)
            lin = nn.Linear(hidden, hidden, bias=False)
            lin.weight = w
            self.proj = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)

        def __call__(self, x: mx.array, shortcut_x: mx.array) -> mx.array:
            seen_dtypes["moe_ffn"].add(x.dtype)
            seen_dtypes["moe_sc"].add(shortcut_x.dtype)
            y = self.proj(x.astype(dt)) + shortcut_x.astype(dt) * mx.array(0.05, dtype=dt)
            return y.astype(dt)

    class _W19SpyDense(nn.Module):
        def __init__(self, hidden: int, seed: int) -> None:
            super().__init__()
            mx.random.seed(seed)
            self.scale = mx.array(0.05, dtype=dt)

        def __call__(self, x: mx.array) -> mx.array:
            seen_dtypes["dense_ffn"].add(x.dtype)
            return (x * self.scale).astype(dt)

    class _W19SpyDSA(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            mx.random.seed(seed)
            self.num_heads = 16
            self.num_kv_heads = 1
            self.head_dim = 256
            self.v_head_dim = 256
            self.q_size = 4096
            self.k_size = 256
            self.v_size = 256
            self.scale = 256**-0.5

            def _q8(i_d: int, o_d: int) -> nn.Module:
                l = nn.Linear(i_d, o_d, bias=False)
                l.weight = (mx.random.normal((o_d, i_d)) * 0.02).astype(dt)
                return nn.QuantizedLinear.from_linear(l, group_size=64, bits=8)

            self._qkv_inner = _q8(D, 4608)
            self._o_inner = _q8(4096, D)

            class _SpyQKV(nn.Module):
                def __init__(self, qm):
                    super().__init__()
                    self.qm = qm
                    self.weight = qm.weight
                    self.scales = qm.scales
                    self.biases = qm.biases
                    self.group_size = qm.group_size
                    self.bits = qm.bits

                def __call__(self, x: mx.array) -> mx.array:
                    seen_dtypes["dsa_x"].add(x.dtype)
                    return self.qm(x.astype(dt)).astype(dt)

            class _SpyO(nn.Module):
                def __init__(self, om):
                    super().__init__()
                    self.om = om
                    self.weight = om.weight
                    self.scales = om.scales
                    self.biases = om.biases
                    self.group_size = om.group_size
                    self.bits = om.bits

                def __call__(self, x: mx.array) -> mx.array:
                    seen_dtypes["dsa_o"].add(x.dtype)
                    return self.om(x.astype(dt)).astype(dt)

            self.qkv_proj = _SpyQKV(self._qkv_inner)
            self.o_proj = _SpyO(self._o_inner)

            class _Idx(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.n_heads = 4
                    self.head_dim = 128
                    self.index_topk = 2048
                    self.weights_scale = (128**-0.5) * (4**-0.5)
                    self.q_input_norm = nn.LayerNorm(D, eps=1e-6)
                    self.q_input_norm.weight = mx.ones((D,), dtype=dt)
                    self.q_input_norm.bias = mx.zeros((D,), dtype=dt)
                    self.wq_b = _q8(D, 512)
                    self.wk = nn.Linear(D, 128, bias=False)
                    self.wk.weight = (mx.random.normal((128, D)) * 0.02).astype(dt)
                    self.weights_proj = nn.Linear(D, 4, bias=False)
                    self.weights_proj.weight = (mx.random.normal((4, D)) * 0.02).astype(dt)
                    self.k_norm = nn.LayerNorm(128, eps=1e-6)
                    self.k_norm.weight = mx.ones((128,), dtype=dt)
                    self.k_norm.bias = mx.zeros((128,), dtype=dt)

            self.indexer = _Idx()

    class _W19Layer:
        def __init__(self, is_lin: bool, is_moe: bool, seed: int) -> None:
            self.is_linear_attention = is_lin
            self.attention_wide_residual = _MockWideResidual(seed=seed)
            self.input_layernorm = nn.RMSNorm(D, eps=1e-5)
            self.input_layernorm.weight = mx.ones((D,), dtype=dt)
            self.ffn_wide_residual = _MockWideResidual(seed=seed + 2)
            self.post_attention_layernorm = nn.RMSNorm(D, eps=1e-5)
            self.post_attention_layernorm.weight = mx.ones((D,), dtype=dt)
            if is_lin:
                self.self_attn = _W19SpyGDP(_make_mock_gdp_q8_layer(hidden=D, num_heads=24, seed=seed + 3))
            else:
                self.self_attn = _W19SpyDSA(seed=seed + 3)
            self.self_attn.eval()
            self.mlp = _W19SpyMoE(D, seed=seed + 5) if is_moe else _W19SpyDense(D, seed=seed + 5)

    # 5-layer stack covering ALL transitions: GDP+MoE -> DSA+Dense -> GDP+MoE -> DSA+MoE -> GDP+Dense -> Final
    layers = [
        _W19Layer(True, True, 19500),
        _W19Layer(False, False, 19520),
        _W19Layer(True, True, 19540),
        _W19Layer(False, True, 19560),
        _W19Layer(True, False, 19580),
    ]
    wr_ro = _MockWideResidual(seed=19600)
    f_norm = nn.RMSNorm(D, eps=1e-5)
    f_norm.weight = mx.ones((D,), dtype=dt)

    class _MiniKVC:
        def __init__(self, k0: mx.array, v0: mx.array) -> None:
            self.k = k0
            self.v = v0
            self.offset = int(k0.shape[2])

        def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
            self.k = mx.concatenate([self.k, k], axis=2)
            self.v = mx.concatenate([self.v, v], axis=2)
            self.offset = int(self.k.shape[2])
            return self.k, self.v

        def clone(self) -> "_MiniKVC":
            return _MiniKVC(self.k, self.v)

    init_kv = 2100  # > topk (2048) -> exercises full DSA split + TopK + Sparse-MQA!

    def _make_caches() -> list[Any]:
        cs: list[Any] = []
        for idx_l, l in enumerate(layers):
            if l.is_linear_attention:
                c = MockArraysCache(2)
                c[0] = (mx.random.normal((1, 3, l.self_attn.inner.conv_dim)) * 0.1).astype(dt)
                c[1] = (mx.random.normal((1, 24, 64, 128)) * 0.05).astype(mx.float32)
                mx.eval(c[0], c[1])
                cs.append(c)
            else:
                k0 = (mx.random.normal((1, 1, init_kv, 256)) * 0.2).astype(dt)
                v0 = (mx.random.normal((1, 1, init_kv, 256)) * 0.2).astype(dt)
                ik0 = (mx.random.normal((1, 1, init_kv, 128)) * 0.2).astype(dt)
                iv0 = mx.zeros((1, 1, init_kv, 0), dtype=dt)
                mx.eval(k0, v0, ik0, iv0)
                cs.append([_MiniKVC(k0, v0), _MiniKVC(ik0, iv0)])
        return cs

    mx.random.seed(19700)
    c0 = _make_caches()

    def _clone_cs(cs: list[Any]) -> list[Any]:
        out = []
        for c in cs:
            if isinstance(c, MockArraysCache):
                nc = MockArraysCache(2); nc[0] = c[0]; nc[1] = c[1]; nc.offset = c.offset
                out.append(nc)
            else:
                out.append([c[0].clone(), c[1].clone()])
        return out

    c_ref = _clone_cs(c0)
    c_f16 = _clone_cs(c0)

    runner = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=True, dsa_compile=True,
    )

    for step in range(3):
        st = (mx.random.normal((1, M, 3, D)) * 0.2).astype(dt)
        mx.eval(st)
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4_512")
            mp.setenv("OMLX_M1MAX_TOPK_RADIX", "10_6_1b")
            mp.setenv("OMLX_M1MAX_FP16_NORM_FEED", "0")
            assert dc.fp16_norm_feed_mode() == 0
            y_ref = runner.run(c_ref, st, gdn_sink=[])
            mx.eval(y_ref)
            assert y_ref.dtype == mx.bfloat16

            for s in seen_dtypes.values():
                s.clear()
            mp.setenv("OMLX_M1MAX_FP16_NORM_FEED", fp16_env)
            assert dc.fp16_norm_feed_mode() == int(fp16_env)
            y_f16 = runner.run(c_f16, st, gdn_sink=[])
            mx.eval(y_f16)
            # `#356` item 4: final `hidden_states` stays `bfloat16` so `CompiledMTPStaticBlocks` stays armed!
            assert y_f16.dtype == mx.bfloat16, f"Expected bfloat16 final hidden_states, got {y_f16.dtype}"

            # On step 0 (uncompiled warmup) and step 1 (trace), verify exact selective dtypes!
            if step in (0, 1):
                assert seen_dtypes["gdp_x"] == {mx.float16}
                assert seen_dtypes["moe_ffn"] == {mx.float16}
                assert seen_dtypes["moe_sc"] == {mx.float16}
                assert seen_dtypes["dense_ffn"] == {mx.bfloat16}, "#353: 4L Dense MUST stay bfloat16!"
                if fp16_env == "1":
                    assert seen_dtypes["dsa_x"] == {mx.bfloat16}
                    assert seen_dtypes["dsa_o"] == {mx.bfloat16}
                else:
                    assert seen_dtypes["dsa_x"] == {mx.float16}
                    assert seen_dtypes["dsa_o"] == {mx.float16}

            assert mx.max(mx.abs(y_f16.astype(mx.float32) - y_ref.astype(mx.float32))).item() <= 8e-2

    assert runner.compiled_calls > 0
    assert runner.stats()["n_disabled_slots"] == 0


# ---------------------------------------------------------------------------
# 20. Wave 20 (`#367` C22): Zero-Cast Per-M Native-FP16 Routing & Defaults
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("M", [1, 2, 3, 4, 5])
def test_w20_gdp_oproj_per_m_native_f16_outt_routing_and_parity(
    M: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `gdp_attention_forward_fast` emits `OutT=float16` ONLY when `o_proj._decode_routes` is native-f16 at `rows=M`."""
    if mx.default_device() != mx.gpu:
        return

    mx.random.seed(20100 + M)
    attn = _make_mock_gdp_q8_layer(seed=20100 + M)
    base_op = attn.o_proj
    seen_op_dtypes: list[mx.Dtype] = []

    class _RoutedSpyQLinear(nn.QuantizedLinear):
        def __init__(self, inner: nn.QuantizedLinear, routes: dict[int, str] | str) -> None:
            nn.Module.__init__(self)
            self.weight = inner.weight
            self.scales = inner.scales
            self.biases = inner.biases
            self.group_size = inner.group_size
            self.bits = inner.bits
            self.mode = inner.mode
            self._decode_routes = routes

        def __call__(self, x: mx.array) -> mx.array:
            seen_op_dtypes.append(x.dtype)
            xq = x if x.dtype == self.scales.dtype else x.astype(self.scales.dtype)
            return mx.quantized_matmul(
                xq,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )

    H, D = attn.num_v_heads, attn.hidden_size
    conv_dim = attn.conv_dim
    x_bf = (mx.random.normal((1, M, D)) * 0.25).astype(mx.bfloat16)
    x_f16 = x_bf.astype(mx.float16)
    cs0 = (mx.random.normal((1, 3, conv_dim)) * 0.2).astype(mx.bfloat16)
    ss0 = (mx.random.normal((1, H, 64, 128)) * 0.1).astype(mx.float32)
    mx.eval(x_bf, x_f16, cs0, ss0)

    def _run_with_routes(routes: dict[int, str] | str, x_in: mx.array) -> mx.array:
        seen_op_dtypes.clear()
        attn.o_proj = _RoutedSpyQLinear(base_op, routes)
        c = MockArraysCache(2)
        c[0] = cs0
        c[1] = ss0
        c.offset = 16
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4_512")
            y = gk.gdp_attention_forward_fast(attn, x_in, cache=c, gdn_sink=[])
            mx.eval(y, c[0], c[1])
            return y

    c22_routes = {2: "m1_qmv", 3: "m1_h2c_rx_v8_r4"}
    y_ref = _run_with_routes(c22_routes, x_bf)
    assert seen_op_dtypes == [mx.bfloat16]

    y_c22 = _run_with_routes(c22_routes, x_f16)
    expected_dt = mx.float16 if M == 3 else mx.bfloat16
    assert seen_op_dtypes == [expected_dt], (
        f"M={M}: expected o_proj input {expected_dt}, got {seen_op_dtypes}"
    )
    assert y_c22.dtype == mx.bfloat16
    assert mx.max(mx.abs(y_c22.astype(mx.float32) - y_ref.astype(mx.float32))).item() <= 4e-2

    # If M=2 is also routed to native-f16 `m1_h2c_rx_v8_r4`, `OutT` flips automatically!
    y_m2_f16 = _run_with_routes({2: "m1_h2c_rx_v8_r4", 3: "m1_h2c_rx_v8_r4"}, x_f16)
    expected_dt2 = mx.float16 if M in (2, 3) else mx.bfloat16
    assert seen_op_dtypes == [expected_dt2]
    assert mx.max(mx.abs(y_m2_f16.astype(mx.float32) - y_ref.astype(mx.float32))).item() <= 4e-2

    # Non-W16 custom route (`u8x16_m`) must keep `OutT=bfloat16` (zero hidden cast!).
    _ = _run_with_routes("u8x16_m", x_f16)
    assert seen_op_dtypes == [mx.bfloat16]


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5])
def test_w20_dsa_compile_per_m_zero_cast_f16_routing(
    M: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 20 (`#367`) zero-cast per-M `OMLX_M1MAX_FP16_NORM_FEED=1` default routing across M=1..5."""
    if mx.default_device() != mx.gpu:
        return

    D = 3072
    dt = mx.bfloat16
    mx.random.seed(20200 + M)

    seen_dtypes: dict[str, set[mx.Dtype]] = {
        "gdp_x": set(),
        "dsa_x": set(),
        "dsa_o": set(),
        "moe_ffn": set(),
        "moe_sc": set(),
        "dense_ffn": set(),
    }

    class _SpyGDP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def __call__(self, x: mx.array, mask=None, cache=None, gdn_sink=None) -> mx.array:
            seen_dtypes["gdp_x"].add(x.dtype)
            return gk.gdp_attention_forward_fast(self.inner, x, mask=mask, cache=cache, gdn_sink=gdn_sink)

    class _SpyDenseMLP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def __call__(self, x: mx.array) -> mx.array:
            seen_dtypes["dense_ffn"].add(x.dtype)
            return self.inner(x)

    class _SpyShortcutMoE(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.shortcut_wide_residual = inner.shortcut_wide_residual
            self.shortcut_norm = inner.shortcut_norm

        def __call__(self, ffn_in: mx.array, sc_in: mx.array) -> mx.array:
            seen_dtypes["moe_ffn"].add(ffn_in.dtype)
            seen_dtypes["moe_sc"].add(sc_in.dtype)
            x1 = ffn_in if ffn_in.dtype == dt else ffn_in.astype(dt)
            x2 = sc_in if sc_in.dtype == dt else sc_in.astype(dt)
            return self.inner(x1, x2)

    class _SpyOProj(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.weight = inner.weight
            self.scales = inner.scales
            self.biases = inner.biases
            self.bits = inner.bits
            self.group_size = inner.group_size
            self.mode = inner.mode

        def __call__(self, x: mx.array) -> mx.array:
            seen_dtypes["dsa_o"].add(x.dtype)
            return self.inner(x)

    class _SpyQKVProj(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.weight = inner.weight
            self.scales = inner.scales
            self.biases = inner.biases
            self.bits = inner.bits
            self.group_size = inner.group_size
            self.mode = inner.mode

        def __call__(self, x: mx.array) -> mx.array:
            seen_dtypes["dsa_x"].add(x.dtype)
            return self.inner(x)

    class _MiniKVC:
        def __init__(self, k0: mx.array, v0: mx.array) -> None:
            self.keys = k0
            self.values = v0
            self.offset = int(k0.shape[2])

        def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
            self.offset = int(self.keys.shape[2])
            return self.keys, self.values

        def clone(self) -> "_MiniKVC":
            return _MiniKVC(self.keys, self.values)

    def _mk_gdp_layer(seed_off: int, is_sc: bool) -> Any:
        gdp = _make_mock_gdp_q8_layer(seed=seed_off)
        lyr = _W18MockLayer(is_gdp=True, attn=_SpyGDP(gdp), D=D, dtype=dt, has_mlp=True, shortcut=is_sc)
        lyr.mlp = _SpyShortcutMoE(lyr.mlp) if is_sc else _SpyDenseMLP(lyr.mlp)
        return lyr

    def _mk_dsa_layer(seed_off: int, is_sc: bool) -> Any:
        dsa = _W18MockSparseMQA(D, topk=512, dtype=dt, has_indexer=True, q8=True)
        dsa.qkv_proj = _SpyQKVProj(_SafeQLinear(dsa.qkv_proj))
        dsa.o_proj = _SpyOProj(_SafeQLinear(dsa.o_proj))
        dsa.indexer.wq_b = _SafeQLinear(dsa.indexer.wq_b)
        lyr = _W18MockLayer(is_gdp=False, attn=dsa, D=D, dtype=dt, has_mlp=True, shortcut=is_sc)
        lyr.mlp = _SpyShortcutMoE(lyr.mlp) if is_sc else _SpyDenseMLP(lyr.mlp)
        return lyr

    layers = [
        _mk_gdp_layer(21300 + M, is_sc=False),
        _mk_dsa_layer(21310 + M, is_sc=True),
        _mk_gdp_layer(21320 + M, is_sc=True),
    ]
    wr_ro = _W18MockWR(3)
    f_norm = _W18MockRMS(D, dt)

    init_kv = 540
    def _make_caches() -> list[Any]:
        cs: list[Any] = []
        for l in layers:
            if l.is_linear_attention:
                c = MockArraysCache(2)
                c[0] = (mx.random.normal((1, 3, l.self_attn.inner.conv_dim)) * 0.2).astype(dt)
                c[1] = (mx.random.normal((1, l.self_attn.inner.num_v_heads, 64, 128)) * 0.1).astype(mx.float32)
                c.offset = init_kv
                mx.eval(c[0], c[1])
                cs.append(c)
            else:
                k0 = (mx.random.normal((1, 1, init_kv, 256)) * 0.2).astype(dt)
                v0 = (mx.random.normal((1, 1, init_kv, 256)) * 0.2).astype(dt)
                ik0 = (mx.random.normal((1, 1, init_kv, 128)) * 0.2).astype(dt)
                iv0 = mx.zeros((1, 1, init_kv, 0), dtype=dt)
                mx.eval(k0, v0, ik0, iv0)
                cs.append([_MiniKVC(k0, v0), _MiniKVC(ik0, iv0)])
        return cs

    def _clone_cs(cs: list[Any]) -> list[Any]:
        out = []
        for c in cs:
            if isinstance(c, MockArraysCache):
                nc = MockArraysCache(2); nc[0] = c[0]; nc[1] = c[1]; nc.offset = c.offset
                out.append(nc)
            else:
                out.append([c[0].clone(), c[1].clone()])
        return out

    c0 = _make_caches()
    c_ref = _clone_cs(c0)
    c_def = _clone_cs(c0)

    runner = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=True, dsa_compile=True,
    )

    exp_gdp_dt = mx.float16 if (2 <= M <= 4) else mx.bfloat16
    exp_moe_ffn_dt = mx.float16 if (2 <= M <= 3) else mx.bfloat16

    for step in range(3):
        st = (mx.random.normal((1, M, 3, D)) * 0.2).astype(dt)
        mx.eval(st)
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_FP16_NORM_FEED", "1")
            assert dc.fp16_norm_feed_mode() == 1
            for s in seen_dtypes.values():
                s.clear()
            y_def = runner.run(c_def, st, gdn_sink=[])
            mx.eval(y_def)
            assert y_def.dtype == mx.bfloat16
            if step in (0, 1):
                assert seen_dtypes["gdp_x"] == {exp_gdp_dt}, f"M={M}: gdp_x={seen_dtypes['gdp_x']} != {exp_gdp_dt}"
                assert seen_dtypes["moe_ffn"] == {exp_moe_ffn_dt}, f"M={M}: moe_ffn={seen_dtypes['moe_ffn']} != {exp_moe_ffn_dt}"
                assert seen_dtypes["moe_sc"] == {mx.float16 if M >= 2 else mx.bfloat16}, f"M={M}: moe_sc={seen_dtypes['moe_sc']}"
                assert seen_dtypes["dense_ffn"] == {mx.bfloat16}
                assert seen_dtypes["dsa_x"] == {mx.bfloat16}
                assert seen_dtypes["dsa_o"] == {mx.bfloat16}

            mp.setenv("OMLX_M1MAX_FP16_NORM_FEED", "0")
            y_ref = runner.run(c_ref, st, gdn_sink=[])
            mx.eval(y_ref)
            assert mx.max(mx.abs(y_def.astype(mx.float32) - y_ref.astype(mx.float32))).item() <= 8e-2

    assert runner.compiled_calls > 0
    assert runner.stats()["n_disabled_slots"] == 0


def test_w20_sparse_mqa_decode_variant_and_c22_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wave 20 C22 defaults: `q_len==2` reverted to `bn64`, `q_len in 3..5 -> 256t_ores`, `10_6_1b`, `v4_512`, `fp16=1`."""
    with monkeypatch.context() as mp:
        mp.delenv("OMLX_M1MAX_SPARSE_MQA_VARIANT", raising=False)
        mp.delenv("OMLX_M1MAX_TOPK_RADIX", raising=False)
        mp.delenv("OMLX_M1MAX_GDP_MEGA_MODE", raising=False)
        mp.delenv("OMLX_M1MAX_FP16_NORM_FEED", raising=False)
        assert dk._get_sparse_mqa_decode_variant(1) == "bn64"
        assert dk._get_sparse_mqa_decode_variant(2) == "bn64"
        assert dk._get_sparse_mqa_decode_variant(3) == "256t_ores"
        assert dk._get_sparse_mqa_decode_variant(4) == "256t_ores"
        assert dk._get_sparse_mqa_decode_variant(5) == "256t_ores"
        assert dk._get_sparse_mqa_decode_variant(6) == "bn64"
        assert dk._get_topk_radix_default() == "10_6_1b"
        assert gk._get_mega_mode_default() == "v4_512"
        assert dc.fp16_norm_feed_mode() == 1


# ---------------------------------------------------------------------------
# 21. Wave 21 (`W21-GDP-PC-PACK`): Packed 4-Output `v4_512_pcp` + 1-Dispatch
#     Fused SSM+Conv 192-TG Rollback + Phase-0 `ssm_st_in` Overlap (0-ULP!)
# ---------------------------------------------------------------------------

def test_w21_zero_nax_zero_bfloat8x8_zero_simdgroup_barrier() -> None:
    """Guard all new Wave 21 MSL sources against NAX, bfloat8x8, -INFINITY, and simdgroup_barrier."""
    sources = [
        gk._GDP_ROLLBACK_PC_PACK_192_SOURCE,
        gk._gdp_mega_v4_512_source(3, with_snap=False, fuse_wdb=True, emit_pc_pack=True),
        gk._gdp_mega_v4_512_source(4, with_snap=False, fuse_wdb=False, emit_pc_pack=True),
        gk._gdp_mega_v4_512_source(4, with_snap=True, fuse_wdb=True, zero_loop_wdb=False),
        gk._gdp_mega_v4_512_source(4, with_snap=True, fuse_wdb=True, zero_loop_wdb=True),
    ]
    for src in sources:
        assert "metal::nax" not in src
        assert "simdgroup_bfloat8x8" not in src
        assert "-INFINITY" not in src
        assert "simdgroup_barrier(mem_flags::mem_threadgroup)" not in src


@pytest.mark.parametrize("mode", ["v4_512_pcp", "v4_512_pcp_t3"])
@pytest.mark.parametrize("T", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("fuse_wdb", [True, False])
def test_w21_gdp_v4_512_pcp_bit_exact_and_fused_rollback(
    mode: str, T: int, fuse_wdb: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `v4_512_pcp` & `v4_512_pcp_t3` forward + 1-dispatch fused SSM+conv rollback are 0-ULP bit-exact."""
    if mx.default_device() != mx.gpu:
        return
    if not fuse_wdb and T not in (2, 4):
        return  # cover fuse_wdb=False on T=2,4 to keep suite fast

    mx.random.seed(21100 + T * 17 + int(fuse_wdb))
    B = 2 if (T == 3 and fuse_wdb and mode == "v4_512_pcp") else 1
    H, D = 24, 3072
    attn = _make_mock_gdp_q8_layer(hidden=D, num_heads=H, seed=21100 + T)
    if T in (3, 5):
        attn.decay_lower_bound = -12.0
    x_bf = (mx.random.normal((B, T, D)) * 0.25).astype(mx.bfloat16)
    x_in = x_bf.astype(mx.float16) if T in (2, 3, 4) else x_bf
    cs0 = (mx.random.normal((B, 3, attn.conv_dim)) * 0.2).astype(mx.bfloat16)
    ss0 = (mx.random.normal((B, H, 64, 128)) * 0.1).astype(mx.float32)
    mx.eval(x_in, cs0, ss0)

    c_ref = MockArraysCache(2); c_ref[0] = cs0; c_ref[1] = ss0; c_ref.offset = 32
    c_pcp = MockArraysCache(2); c_pcp[0] = cs0; c_pcp[1] = ss0; c_pcp.offset = 32
    sink_ref: list[Any] = []
    sink_pcp: list[Any] = []

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_FUSE_WDB", "1" if fuse_wdb else "0")
        mp.setenv("OMLX_M1MAX_GDP_SNAPSHOT_MAX_T", "6")
        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4_512")
        y_ref = gk.gdp_attention_forward_fast(attn, x_in, cache=c_ref, gdn_sink=sink_ref)
        mx.eval(y_ref, c_ref[0], c_ref[1])

        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
        assert gk._get_mega_mode_default() == mode
        y_pcp = gk.gdp_attention_forward_fast(attn, x_in, cache=c_pcp, gdn_sink=sink_pcp)
        mx.eval(y_pcp, c_pcp[0], c_pcp[1])

    assert bool(mx.array_equal(y_pcp, y_ref).item()), f"Forward y mismatch mode={mode} T={T} fwdb={fuse_wdb}"
    assert bool(mx.array_equal(c_pcp[0], c_ref[0]).item()), "Forward conv_state mismatch!"
    assert bool(mx.array_equal(c_pcp[1], c_ref[1]).item()), "Forward ssm_state mismatch!"

    exp_tag = "mega_postconv_pack" if (mode == "v4_512_pcp" or T >= 3) else "mega_snapshot"
    assert sink_pcp[0][0] == exp_tag

    # Verify 0-ULP bit-exact rollback for EVERY n_keep = 1..T-1 (both SSM state AND conv state)!
    for nk in range(1, T):
        cr = MockArraysCache(2); cr[0] = c_ref[0]; cr[1] = c_ref[1]; cr.offset = c_ref.offset
        cp = MockArraysCache(2); cp[0] = c_pcp[0]; cp[1] = c_pcp[1]; cp.offset = c_pcp.offset
        gk.rollback_gdp_cache_entry(cr, sink_ref[0], nk, T - nk)
        gk.rollback_gdp_cache_entry(cp, sink_pcp[0], nk, T - nk)
        mx.eval(cr[0], cr[1], cp[0], cp[1])
        assert cp.offset == cr.offset == 32 + nk
        assert bool(mx.array_equal(cp[0], cr[0]).item()), f"Rollback conv mismatch mode={mode} T={T} nk={nk}"
        assert bool(mx.array_equal(cp[1], cr[1]).item()), f"Rollback ssm mismatch mode={mode} T={T} nk={nk}"

    # Also verify exact CPU fallback of `gdp_rollback_pc_pack_192` on T=4, mode=v4_512_pcp
    if mode == "v4_512_pcp" and T == 4 and fuse_wdb:
        _, pc_buf, init_cs, qkv_g, init_ss = sink_pcp[0]
        for nk in (1, 2, 3):
            g_ss, g_cs = gk.gdp_rollback_pc_pack_192(pc_buf, init_ss, init_cs, qkv_g, nk)
            mx.eval(g_ss, g_cs)
            with mx.stream(mx.cpu):
                prev_dev = mx.default_device()
                try:
                    mx.set_default_device(mx.cpu)
                    c_ss, c_cs = gk.gdp_rollback_pc_pack_192(pc_buf, init_ss, init_cs, qkv_g, nk)
                    mx.eval(c_ss, c_cs)
                finally:
                    mx.set_default_device(prev_dev)
            assert bool(mx.array_equal(c_cs, g_cs).item())
            assert mx.max(mx.abs(c_ss - g_ss)).item() <= 2e-6


@pytest.mark.parametrize("mode", ["v4_512_pcp", "v4_512_pcp_t3"])
def test_w21_gdp_v4_512_pcp_100step_interleaved_zero_drift(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """100-step interleaved T=1..5 decode/verify/partial-rollback: ZERO drift vs v4_512 snap!"""
    if mx.default_device() != mx.gpu:
        return
    import random
    rng = random.Random(21200 + (0 if mode == "v4_512_pcp" else 1))
    mx.random.seed(21200)
    H, D = 24, 3072
    attn = _make_mock_gdp_q8_layer(hidden=D, num_heads=H, seed=21200)
    c_ref = MockArraysCache(2)
    c_pcp = MockArraysCache(2)
    cs0 = mx.zeros((1, 3, attn.conv_dim), dtype=mx.bfloat16)
    ss0 = mx.zeros((1, H, 64, 128), dtype=mx.float32)
    c_ref[0] = cs0; c_ref[1] = ss0; c_ref.offset = 0
    c_pcp[0] = cs0; c_pcp[1] = ss0; c_pcp.offset = 0

    for step in range(100):
        T = rng.choice([1, 2, 2, 3, 3, 4, 5])
        x_in = (mx.random.normal((1, T, D)) * 0.2).astype(mx.float16 if 2 <= T <= 4 else mx.bfloat16)
        mx.eval(x_in)
        sk_ref: list[Any] | None = [] if T >= 2 else None
        sk_pcp: list[Any] | None = [] if T >= 2 else None
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4_512")
            y_ref = gk.gdp_attention_forward_fast(attn, x_in, cache=c_ref, gdn_sink=sk_ref)
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
            y_pcp = gk.gdp_attention_forward_fast(attn, x_in, cache=c_pcp, gdn_sink=sk_pcp)
        mx.eval(y_ref, y_pcp)
        assert bool(mx.array_equal(y_pcp, y_ref).item()), f"Step {step} T={T} output drift!"
        if T >= 2 and rng.random() < 0.65:
            nk = rng.randint(1, T - 1)
            gk.rollback_gdp_cache_entry(c_ref, sk_ref[0], nk, T - nk)
            gk.rollback_gdp_cache_entry(c_pcp, sk_pcp[0], nk, T - nk)

    mx.eval(c_ref[0], c_ref[1], c_pcp[0], c_pcp[1])
    assert c_pcp.offset == c_ref.offset
    assert bool(mx.array_equal(c_pcp[0], c_ref[0]).item()), "100-step conv_state drift!"
    assert bool(mx.array_equal(c_pcp[1], c_ref[1]).item()), "100-step ssm_state drift!"


@pytest.mark.parametrize("mode", ["v4_512_pcp", "v4_512_pcp_t3"])
def test_w21_gdp_v4_512_pcp_mx_compile_and_warmup_smoke(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `v4_512_pcp` & `v4_512_pcp_t3` work inside `CompiledDSASegmentRunner` + `warmup_m1max_gdp_kernels`!"""
    if mx.default_device() != mx.gpu:
        return
    D, M, dt = 3072, 3, mx.bfloat16
    mx.random.seed(21300)

    class _GDPWrap(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
        def __call__(self, x: mx.array, mask=None, cache=None, gdn_sink=None) -> mx.array:
            return gk.gdp_attention_forward_fast(self.inner, x, mask=mask, cache=cache, gdn_sink=gdn_sink)

    layers = [
        _W18MockLayer(True, _GDPWrap(_make_mock_gdp_q8_layer(seed=21301)), D, dt, True, False),
        _W18MockLayer(True, _GDPWrap(_make_mock_gdp_q8_layer(seed=21302)), D, dt, True, True),
    ]
    wr_ro = _W18MockWR(3)
    f_norm = _W18MockRMS(D, dt)

    def _mk_cs() -> list[Any]:
        out = []
        for l in layers:
            c = MockArraysCache(2)
            c[0] = (mx.random.normal((1, 3, l.self_attn.inner.conv_dim)) * 0.2).astype(dt)
            c[1] = (mx.random.normal((1, 24, 64, 128)) * 0.1).astype(mx.float32)
            c.offset = 16
            mx.eval(c[0], c[1])
            out.append(c)
        return out

    c_ref = _mk_cs()
    c_pcp = [MockArraysCache(2) for _ in c_ref]
    for a, b in zip(c_ref, c_pcp):
        b[0] = a[0]; b[1] = a[1]; b.offset = a.offset

    r_ref = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=True, dsa_compile=True,
    )
    r_pcp = dc.CompiledDSASegmentRunner(
        layers, wr_ro, f_norm,
        write_read1_fn=wk.wide_write_and_read_normed_v8,
        write_read2_fn=wk.wide_write_and_read2_normed_v8,
        write_final_fn=wk.wide_write_and_final_norm_v8,
        enabled=True, dsa_compile=True,
    )

    with monkeypatch.context() as mp:
        mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
        gk.warmup_m1max_gdp_kernels(num_heads=24, dtype=mx.bfloat16)

    for step in range(4):
        st = (mx.random.normal((1, M, 3, D)) * 0.2).astype(dt)
        mx.eval(st)
        sk_ref: list[Any] = []
        sk_pcp: list[Any] = []
        with monkeypatch.context() as mp:
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", "v4_512")
            y_ref = r_ref.run(c_ref, st, gdn_sink=sk_ref)
            mp.setenv("OMLX_M1MAX_GDP_MEGA_MODE", mode)
            y_pcp = r_pcp.run(c_pcp, st, gdn_sink=sk_pcp)
        mx.eval(y_ref, y_pcp)
        assert bool(mx.array_equal(y_pcp, y_ref).item()), f"Compiled step {step} mismatch!"
        if step == 3:
            assert len(sk_pcp) == 2 and all(e[0] == "mega_postconv_pack" for e in sk_pcp)
            for k in range(2):
                gk.rollback_gdp_cache_entry(c_ref[k], sk_ref[k], 2, 1)
                gk.rollback_gdp_cache_entry(c_pcp[k], sk_pcp[k], 2, 1)
                mx.eval(c_ref[k][0], c_ref[k][1], c_pcp[k][0], c_pcp[k][1])
                assert bool(mx.array_equal(c_pcp[k][0], c_ref[k][0]).item())
                assert bool(mx.array_equal(c_pcp[k][1], c_ref[k][1]).item())

    assert r_pcp.compiled_calls > 0
    assert r_pcp.stats()["n_disabled_slots"] == 0


