from __future__ import annotations

import contextlib
import math
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


FOX_PRUNE_THRESH: float = -24.0
_DEVICE_MAX_SMEM_CACHE: dict[int, int] = {}


@contextlib.contextmanager
def fox_prune_threshold(thresh: float):
    """Temporarily overrides FoX Triton block-pruning threshold (e.g. `-1.0e9` for exact unpruned parity audits)."""
    global FOX_PRUNE_THRESH
    prev = FOX_PRUNE_THRESH
    FOX_PRUNE_THRESH = float(thresh)
    try:
        yield
    finally:
        FOX_PRUNE_THRESH = prev


def _get_device_max_smem(device: torch.device) -> int:
    dev_idx = 0 if device.index is None else int(device.index)
    max_smem = _DEVICE_MAX_SMEM_CACHE.get(dev_idx)
    if max_smem is None:
        props = torch.cuda.get_device_properties(dev_idx)
        max_smem = int(
            getattr(props, "shared_memory_per_block_optin", getattr(props, "max_shared_memory_per_block", 0))
        )
        _DEVICE_MAX_SMEM_CACHE[dev_idx] = max_smem
    return max_smem


def _select_fox_tile_config(device: torch.device, head_dim: int) -> tuple[int, int, int, int, int]:
    """
    Backward-compatible tile config query `(block_m, block_n, num_warps, fwd_stages, bwd_stages)`.
    See `_select_fox_kernel_configs` for full asymmetric forward / bwd_dq / bwd_dkv rectangular tiling.
    """
    if head_dim < 128:
        return 64, 64, 4, 3, 3
    max_smem = _get_device_max_smem(device)
    if max_smem >= 160_000:
        return 64, 64, 8, 2, 1
    return 32, 32, 4, 2, 2


def _select_fox_kernel_configs(
    device: torch.device,
    head_dim: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    """
    Returns `((fwd_bm, fwd_bn, fwd_warps, fwd_stages), (dq_bm, dq_bn, dq_warps, dq_stages), (dkv_bm, dkv_bn, dkv_warps, dkv_stages))`:
      - `HEAD_DIM < 128`: `(64, 64, 4, 3)` across all kernels.
      - `HEAD_DIM >= 128` on `< 160 KB` SRAM GPUs (`SM89` RTX 4090 `100 KB`):
        - Forward: `(32, 64, 4, 1)` (`~40 KB <= 48 KB` SRAM -> **2 CTAs/SM** concurrency + 2x wider K/V N-tile; empirically 23% faster than `(64, 32)` on RTX 4090).
        - Bwd dQ & GQA-grouped dKV: `(32, 32, 4, 1)` (`~32 KB <= 48 KB` SRAM -> **2 CTAs/SM** concurrency, 0 spills; empirically 31% faster than 1-CTA `(64, 32)` on RTX 4090).
      - `HEAD_DIM >= 128` on `>= 160 KB` SRAM GPUs (`SM80` A100 `164 KB`, `SM90` H100 `228 KB`):
        - Forward: `(64, 64, 4, 2)` (`80 KB <= 82 KB` SRAM -> **2 CTAs/SM** on both A100 & H100 with 2-stage async pipeline).
        - Bwd dQ & GQA-grouped dKV: `(64, 64, 4, 1)` (`~64 KB <= 82 KB` SRAM -> **2 CTAs/SM** on both A100 & H100).
    """
    if head_dim < 128:
        cfg64 = (64, 64, 4, 3)
        return cfg64, cfg64, cfg64
    max_smem = _get_device_max_smem(device)
    if max_smem >= 160_000:
        return (64, 64, 4, 2), (64, 64, 4, 1), (64, 64, 4, 1)
    return (32, 64, 4, 1), (32, 32, 4, 1), (32, 32, 4, 1)


def fox_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cum_forget_c: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    row_alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Exact PyTorch reference for causal Forgetting Attention (FoX, ICLR 2025):
      q:            (B, H_q, T, D)
      k:            (B, H_kv, T, D)
      v:            (B, H_kv, T, D)
      cum_forget_c: (B, H_q, T) float32 prefix sum of log-forget gates <= 0
      doc_ids:      optional (B, T) int32 monotonically non-decreasing document IDs
      row_alpha:    optional (B, H_q, T) float32 query-row horizon temperature in (0, 1]
    """
    bsz, h_q, seq_len, head_dim = q.shape
    h_kv = k.shape[1]
    if h_q != h_kv:
        rep = h_q // h_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    c_f = cum_forget_c.float()
    decay = c_f.unsqueeze(-1) - c_f.unsqueeze(-2)
    if row_alpha is not None:
        decay = row_alpha.float().unsqueeze(-1) * decay
    scores = scores + decay

    idx = torch.arange(seq_len, device=q.device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
    if doc_ids is not None:
        same_doc = doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
        valid_mask = causal.unsqueeze(0).unsqueeze(0) & same_doc
        scores = scores.masked_fill(~valid_mask, -1.0e30)
    else:
        scores = scores.masked_fill(~causal, -1.0e30)
    probs = torch.softmax(scores, dim=-1)
    if doc_ids is not None:
        probs = probs.masked_fill(~valid_mask, 0.0)
    out = torch.matmul(probs, v.float())
    return out.to(dtype=q.dtype)


if HAS_TRITON:
    @triton.jit
    def _fox_bounds_fast_kernel(
        C, Alpha, Doc, FirstNBlk, LastMBlk,
        stride_cb, stride_ch, stride_cm,
        stride_db, stride_dm,
        stride_fb, stride_fh, stride_fm,
        stride_lb, stride_lh, stride_ln,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        COMPUTE_LAST_M: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
        H_Q: tl.constexpr,
        SEQ_LEN,
        NUM_M_BLOCKS,
        NUM_N_BLOCKS,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_T: tl.constexpr,
        NUM_M_PAD: tl.constexpr,
        NUM_N_PAD: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q

        offs_t = tl.arange(0, BLOCK_T)
        valid_t = offs_t < SEQ_LEN
        vec_off = b_idx * stride_cb + hq_idx * stride_ch + offs_t * stride_cm

        c_t = tl.load(C + vec_off, mask=valid_t, other=0.0).to(tl.float32)
        c_m_max = tl.max(tl.reshape(tl.where(valid_t, c_t, -1.0e20), (NUM_M_PAD, BLOCK_M)), axis=1)
        c_n_min = tl.min(tl.reshape(tl.where(valid_t, c_t, 1.0e20), (NUM_N_PAD, BLOCK_N)), axis=1)

        m_idx = tl.arange(0, NUM_M_PAD)
        n_idx = tl.arange(0, NUM_N_PAD)
        m_blk_valid = m_idx < NUM_M_BLOCKS
        n_blk_valid = n_idx < NUM_N_BLOCKS

        causal_blk = (n_idx[None, :] * BLOCK_N) < ((m_idx[:, None] + 1) * BLOCK_M)
        is_boundary = ((n_idx[None, :] + 1) * BLOCK_N) > (m_idx[:, None] * BLOCK_M)
        diff_max = c_m_max[:, None] - c_n_min[None, :]

        if HAS_ROW_ALPHA:
            alpha_t = tl.load(Alpha + vec_off, mask=valid_t, other=1.0).to(tl.float32)
            alpha_m_min = tl.min(tl.reshape(tl.where(valid_t, alpha_t, 1.0e20), (NUM_M_PAD, BLOCK_M)), axis=1)
            alpha_m_max = tl.max(tl.reshape(tl.where(valid_t, alpha_t, 0.0), (NUM_M_PAD, BLOCK_M)), axis=1)
            decay_bound = tl.where(
                diff_max <= 0.0,
                alpha_m_min[:, None] * diff_max,
                alpha_m_max[:, None] * diff_max,
            )
        else:
            decay_bound = diff_max

        active = causal_blk & m_blk_valid[:, None] & n_blk_valid[None, :] & (is_boundary | (decay_bound > PRUNE_THRESH))
        if HAS_DOC_MASK:
            doc_t = tl.load(Doc + b_idx * stride_db + offs_t * stride_dm, mask=valid_t, other=0).to(tl.int32)
            doc_m_min = tl.min(tl.reshape(tl.where(valid_t, doc_t, 2147483647), (NUM_M_PAD, BLOCK_M)), axis=1)
            doc_n_max = tl.max(tl.reshape(tl.where(valid_t, doc_t, -1), (NUM_N_PAD, BLOCK_N)), axis=1)
            active = active & (doc_n_max[None, :] >= doc_m_min[:, None])

        first_n = tl.min(tl.where(active, n_idx[None, :], NUM_N_BLOCKS), axis=1).to(tl.int32)
        tl.store(
            FirstNBlk + b_idx * stride_fb + hq_idx * stride_fh + m_idx * stride_fm,
            first_n,
            mask=m_blk_valid,
        )
        if COMPUTE_LAST_M:
            last_m = tl.max(tl.where(active, m_idx[:, None], -1), axis=0).to(tl.int32)
            tl.store(
                LastMBlk + b_idx * stride_lb + hq_idx * stride_lh + n_idx * stride_ln,
                last_m,
                mask=n_blk_valid,
            )

    @triton.jit
    def _fox_m_stats_kernel(
        C, Alpha, Doc, CmMax, AlphaMMin, AlphaMMax, DocMMin,
        stride_cb, stride_ch, stride_cm,
        stride_db, stride_dm,
        stride_mb, stride_mh, stride_mm,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        H_Q: tl.constexpr,
        SEQ_LEN,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < SEQ_LEN
        vec_off = b_idx * stride_cb + hq_idx * stride_ch + offs_m * stride_cm
        stat_off = b_idx * stride_mb + hq_idx * stride_mh + pid_m * stride_mm

        c_m = tl.load(C + vec_off, mask=m_valid, other=0.0).to(tl.float32)
        c_m_max = tl.max(tl.where(m_valid, c_m, -1.0e20), axis=0)
        tl.store(CmMax + stat_off, c_m_max)

        if HAS_ROW_ALPHA:
            a_m = tl.load(Alpha + vec_off, mask=m_valid, other=1.0).to(tl.float32)
            tl.store(AlphaMMin + stat_off, tl.min(tl.where(m_valid, a_m, 1.0e20), axis=0))
            tl.store(AlphaMMax + stat_off, tl.max(tl.where(m_valid, a_m, 0.0), axis=0))
        if HAS_DOC_MASK:
            d_m = tl.load(Doc + b_idx * stride_db + offs_m * stride_dm, mask=m_valid, other=0).to(tl.int32)
            tl.store(DocMMin + stat_off, tl.min(tl.where(m_valid, d_m, 2147483647), axis=0))

    @triton.jit
    def _fox_n_stats_kernel(
        C, Doc, CnMin, DocNMax,
        stride_cb, stride_ch, stride_cm,
        stride_db, stride_dm,
        stride_nb, stride_nh, stride_nn,
        HAS_DOC_MASK: tl.constexpr,
        H_Q: tl.constexpr,
        SEQ_LEN,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_valid = offs_n < SEQ_LEN
        vec_off = b_idx * stride_cb + hq_idx * stride_ch + offs_n * stride_cm
        stat_off = b_idx * stride_nb + hq_idx * stride_nh + pid_n * stride_nn

        c_n = tl.load(C + vec_off, mask=n_valid, other=0.0).to(tl.float32)
        c_n_min = tl.min(tl.where(n_valid, c_n, 1.0e20), axis=0)
        tl.store(CnMin + stat_off, c_n_min)

        if HAS_DOC_MASK:
            d_n = tl.load(Doc + b_idx * stride_db + offs_n * stride_dm, mask=n_valid, other=0).to(tl.int32)
            tl.store(DocNMax + stat_off, tl.max(tl.where(n_valid, d_n, -1), axis=0))

    @triton.jit
    def _fox_first_n_tiled_kernel(
        CmMax, CnMin, AlphaMMin, AlphaMMax, DocMMin, DocNMax, FirstNBlk,
        stride_mb, stride_mh, stride_mm,
        stride_nb, stride_nh, stride_nn,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
        H_Q: tl.constexpr,
        NUM_M_BLOCKS,
        NUM_N_BLOCKS,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_N: tl.constexpr,
    ):
        pid_tm = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q

        m_offs = pid_tm * TILE_M + tl.arange(0, TILE_M)
        m_valid = m_offs < NUM_M_BLOCKS
        m_base = b_idx * stride_mb + hq_idx * stride_mh + m_offs * stride_mm
        n_base = b_idx * stride_nb + hq_idx * stride_nh

        c_m_max = tl.load(CmMax + m_base, mask=m_valid, other=-1.0e20)
        if HAS_ROW_ALPHA:
            a_m_min = tl.load(AlphaMMin + m_base, mask=m_valid, other=1.0e20)
            a_m_max = tl.load(AlphaMMax + m_base, mask=m_valid, other=0.0)
        if HAS_DOC_MASK:
            d_m_min = tl.load(DocMMin + m_base, mask=m_valid, other=2147483647)

        max_m_end = tl.minimum((pid_tm + 1) * TILE_M, NUM_M_BLOCKS) * BLOCK_M
        max_n_blk = (max_m_end + BLOCK_N - 1) // BLOCK_N
        max_n_blk = tl.minimum(max_n_blk, NUM_N_BLOCKS)

        first_n = tl.full([TILE_M], NUM_N_BLOCKS, dtype=tl.int32)
        for start_n_blk in range(0, max_n_blk, TILE_N):
            n_offs = start_n_blk + tl.arange(0, TILE_N)
            n_valid = n_offs < max_n_blk
            n_ptrs = n_base + n_offs * stride_nn

            c_n_min = tl.load(CnMin + n_ptrs, mask=n_valid, other=1.0e20)
            causal_blk = (n_offs[None, :] * BLOCK_N) < ((m_offs[:, None] + 1) * BLOCK_M)
            is_boundary = ((n_offs[None, :] + 1) * BLOCK_N) > (m_offs[:, None] * BLOCK_M)
            diff_max = c_m_max[:, None] - c_n_min[None, :]
            if HAS_ROW_ALPHA:
                decay_bound = tl.where(
                    diff_max <= 0.0,
                    a_m_min[:, None] * diff_max,
                    a_m_max[:, None] * diff_max,
                )
            else:
                decay_bound = diff_max
            active = causal_blk & m_valid[:, None] & n_valid[None, :] & (is_boundary | (decay_bound > PRUNE_THRESH))
            if HAS_DOC_MASK:
                d_n_max = tl.load(DocNMax + n_ptrs, mask=n_valid, other=-1)
                active = active & (d_n_max[None, :] >= d_m_min[:, None])

            cand = tl.min(tl.where(active, n_offs[None, :], NUM_N_BLOCKS), axis=1).to(tl.int32)
            first_n = tl.minimum(first_n, cand)

        tl.store(FirstNBlk + m_base, first_n, mask=m_valid)

    @triton.jit
    def _fox_last_m_tiled_kernel(
        CmMax, CnMin, AlphaMMin, AlphaMMax, DocMMin, DocNMax, LastMBlk,
        stride_mb, stride_mh, stride_mm,
        stride_nb, stride_nh, stride_nn,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
        H_Q: tl.constexpr,
        NUM_M_BLOCKS,
        NUM_N_BLOCKS,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_N: tl.constexpr,
    ):
        pid_tn = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q

        n_offs = pid_tn * TILE_N + tl.arange(0, TILE_N)
        n_valid = n_offs < NUM_N_BLOCKS
        m_base = b_idx * stride_mb + hq_idx * stride_mh
        n_base = b_idx * stride_nb + hq_idx * stride_nh + n_offs * stride_nn

        c_n_min = tl.load(CnMin + n_base, mask=n_valid, other=1.0e20)
        if HAS_DOC_MASK:
            d_n_max = tl.load(DocNMax + n_base, mask=n_valid, other=-1)

        min_m_blk = (pid_tn * TILE_N * BLOCK_N) // BLOCK_M
        last_m = tl.full([TILE_N], -1, dtype=tl.int32)

        for start_m_blk in range(min_m_blk, NUM_M_BLOCKS, TILE_M):
            m_offs = start_m_blk + tl.arange(0, TILE_M)
            m_valid = m_offs < NUM_M_BLOCKS
            m_ptrs = m_base + m_offs * stride_mm

            c_m_max = tl.load(CmMax + m_ptrs, mask=m_valid, other=-1.0e20)
            causal_blk = (n_offs[None, :] * BLOCK_N) < ((m_offs[:, None] + 1) * BLOCK_M)
            is_boundary = ((n_offs[None, :] + 1) * BLOCK_N) > (m_offs[:, None] * BLOCK_M)
            diff_max = c_m_max[:, None] - c_n_min[None, :]
            if HAS_ROW_ALPHA:
                a_m_min = tl.load(AlphaMMin + m_ptrs, mask=m_valid, other=1.0e20)
                a_m_max = tl.load(AlphaMMax + m_ptrs, mask=m_valid, other=0.0)
                decay_bound = tl.where(
                    diff_max <= 0.0,
                    a_m_min[:, None] * diff_max,
                    a_m_max[:, None] * diff_max,
                )
            else:
                decay_bound = diff_max
            active = causal_blk & m_valid[:, None] & n_valid[None, :] & (is_boundary | (decay_bound > PRUNE_THRESH))
            if HAS_DOC_MASK:
                d_m_min = tl.load(DocMMin + m_ptrs, mask=m_valid, other=2147483647)
                active = active & (d_n_max[None, :] >= d_m_min[:, None])

            cand = tl.max(tl.where(active, m_offs[:, None], -1), axis=0).to(tl.int32)
            last_m = tl.maximum(last_m, cand)

        tl.store(LastMBlk + n_base, last_m, mask=n_valid)

    @triton.jit
    def _fox_fwd_kernel(
        Q, K, V, C, Alpha, Out, LSE, Doc, FirstNBlk,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_cb, stride_ch, stride_cm,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_db, stride_dm,
        stride_fb, stride_fh, stride_fm,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        SEQ_LEN,
        SM_SCALE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = hq_idx // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_valid = offs_m < SEQ_LEN

        q_ptrs = Q + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        m_vec_off = b_idx * stride_cb + hq_idx * stride_ch + offs_m * stride_cm

        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)
        c_m = tl.load(C + m_vec_off, mask=m_valid, other=0.0).to(tl.float32)
        c_m_max = tl.max(tl.where(m_valid, c_m, -1.0e20), axis=0)
        if HAS_ROW_ALPHA:
            alpha_m = tl.load(Alpha + m_vec_off, mask=m_valid, other=1.0).to(tl.float32)
            alpha_m_min = tl.min(tl.where(m_valid, alpha_m, 1.0e20), axis=0)
            alpha_m_max = tl.max(tl.where(m_valid, alpha_m, 0.0), axis=0)
        if HAS_DOC_MASK:
            doc_m = tl.load(Doc + b_idx * stride_db + offs_m * stride_dm, mask=m_valid, other=0).to(tl.int32)
            doc_m_min = tl.min(tl.where(m_valid, doc_m, 2147483647), axis=0)

        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        first_n_blk = tl.load(FirstNBlk + b_idx * stride_fb + hq_idx * stride_fh + pid_m * stride_fm)
        start_n_init = first_n_blk * BLOCK_N
        max_n = tl.minimum(SEQ_LEN, (pid_m + 1) * BLOCK_M)
        for start_n in range(start_n_init, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < SEQ_LEN

            c_n_ptrs = C + b_idx * stride_cb + hq_idx * stride_ch + offs_n * stride_cm
            c_n = tl.load(c_n_ptrs, mask=n_valid, other=0.0).to(tl.float32)
            c_n_min = tl.min(tl.where(n_valid, c_n, 1.0e20), axis=0)

            is_boundary = (start_n + BLOCK_N) > (pid_m * BLOCK_M)
            diff_max = c_m_max - c_n_min
            if HAS_ROW_ALPHA:
                decay_bound = tl.where(diff_max <= 0.0, alpha_m_min * diff_max, alpha_m_max * diff_max)
            else:
                decay_bound = diff_max
            run_tile = is_boundary | (decay_bound > PRUNE_THRESH)
            if HAS_DOC_MASK:
                doc_n = tl.load(Doc + b_idx * stride_db + offs_n * stride_dm, mask=n_valid, other=0).to(tl.int32)
                doc_n_max = tl.max(tl.where(n_valid, doc_n, -1), axis=0)
                run_tile = run_tile & (doc_n_max >= doc_m_min)

            if run_tile:
                k_ptrs = K + b_idx * stride_kb + hkv_idx * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
                v_ptrs = V + b_idx * stride_vb + hkv_idx * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

                k = tl.load(k_ptrs, mask=n_valid[:, None], other=0.0)
                v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)

                if HAS_ROW_ALPHA:
                    decay_mn = alpha_m[:, None] * (c_m[:, None] - c_n[None, :])
                else:
                    decay_mn = c_m[:, None] - c_n[None, :]
                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * SM_SCALE + decay_mn
                causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_valid[:, None] & n_valid[None, :]
                if HAS_DOC_MASK:
                    causal_mask = causal_mask & (doc_m[:, None] == doc_n[None, :])
                qk = tl.where(causal_mask, qk, -1.0e30)

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.where(causal_mask, tl.math.exp2((qk - m_ij[:, None]) * 1.4426950408889634), 0.0)
                alpha = tl.math.exp2((m_i - m_ij) * 1.4426950408889634)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_ij

        safe_l = tl.where(m_valid & (l_i > 0.0), l_i, 1.0)
        out = acc / safe_l[:, None]
        lse = tl.where(m_valid, m_i + tl.log(safe_l), 0.0)

        o_ptrs = Out + b_idx * stride_ob + hq_idx * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        lse_ptrs = LSE + b_idx * stride_cb + hq_idx * stride_ch + offs_m * stride_cm
        tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=m_valid[:, None])
        tl.store(lse_ptrs, lse, mask=m_valid)

    @triton.jit
    def _fox_bwd_preprocess_delta_kernel(
        Out, dO, Delta,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_db, stride_dh, stride_dm,
        H_Q: tl.constexpr,
        SEQ_LEN,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_valid = offs_m < SEQ_LEN

        o_ptrs = Out + b_idx * stride_ob + hq_idx * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        do_ptrs = dO + b_idx * stride_dob + hq_idx * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod

        o_val = tl.load(o_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        do_val = tl.load(do_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        delta_m = tl.sum(o_val * do_val, axis=1)

        tl.store(Delta + b_idx * stride_db + hq_idx * stride_dh + offs_m * stride_dm, delta_m, mask=m_valid)

    @triton.jit
    def _fox_bwd_dq_kernel(
        Q, K, V, C, Alpha, LSE, Delta, dO, dQ, dC_row, dAlpha, Doc, FirstNBlk,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_cb, stride_ch, stride_cm,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_db, stride_dm,
        stride_fb, stride_fh, stride_fm,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        SEQ_LEN,
        SM_SCALE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = hq_idx // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_valid = offs_m < SEQ_LEN

        q_ptrs = Q + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        do_ptrs = dO + b_idx * stride_dob + hq_idx * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod
        vec_offset = b_idx * stride_cb + hq_idx * stride_ch + offs_m * stride_cm

        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=m_valid[:, None], other=0.0)
        c_m = tl.load(C + vec_offset, mask=m_valid, other=0.0).to(tl.float32)
        lse_m = tl.load(LSE + vec_offset, mask=m_valid, other=0.0).to(tl.float32)
        delta_m = tl.load(Delta + vec_offset, mask=m_valid, other=0.0).to(tl.float32)
        c_m_max = tl.max(tl.where(m_valid, c_m, -1.0e20), axis=0)
        if HAS_ROW_ALPHA:
            alpha_m = tl.load(Alpha + vec_offset, mask=m_valid, other=1.0).to(tl.float32)
            alpha_m_min = tl.min(tl.where(m_valid, alpha_m, 1.0e20), axis=0)
            alpha_m_max = tl.max(tl.where(m_valid, alpha_m, 0.0), axis=0)
            dalpha_acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        if HAS_DOC_MASK:
            doc_m = tl.load(Doc + b_idx * stride_db + offs_m * stride_dm, mask=m_valid, other=0).to(tl.int32)
            doc_m_min = tl.min(tl.where(m_valid, doc_m, 2147483647), axis=0)

        dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        dc_row_acc = tl.zeros([BLOCK_M], dtype=tl.float32)

        first_n_blk = tl.load(FirstNBlk + b_idx * stride_fb + hq_idx * stride_fh + pid_m * stride_fm)
        start_n_init = first_n_blk * BLOCK_N
        max_n = tl.minimum(SEQ_LEN, (pid_m + 1) * BLOCK_M)
        for start_n in range(start_n_init, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < SEQ_LEN

            c_n = tl.load(C + b_idx * stride_cb + hq_idx * stride_ch + offs_n * stride_cm, mask=n_valid, other=0.0).to(tl.float32)
            c_n_min = tl.min(tl.where(n_valid, c_n, 1.0e20), axis=0)

            is_boundary = (start_n + BLOCK_N) > (pid_m * BLOCK_M)
            diff_max = c_m_max - c_n_min
            if HAS_ROW_ALPHA:
                decay_bound = tl.where(diff_max <= 0.0, alpha_m_min * diff_max, alpha_m_max * diff_max)
            else:
                decay_bound = diff_max
            run_tile = is_boundary | (decay_bound > PRUNE_THRESH)
            if HAS_DOC_MASK:
                doc_n = tl.load(Doc + b_idx * stride_db + offs_n * stride_dm, mask=n_valid, other=0).to(tl.int32)
                doc_n_max = tl.max(tl.where(n_valid, doc_n, -1), axis=0)
                run_tile = run_tile & (doc_n_max >= doc_m_min)

            if run_tile:
                k_ptrs = K + b_idx * stride_kb + hkv_idx * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
                v_ptrs = V + b_idx * stride_vb + hkv_idx * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=n_valid[:, None], other=0.0)
                v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)

                c_diff = c_m[:, None] - c_n[None, :]
                if HAS_ROW_ALPHA:
                    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * SM_SCALE + alpha_m[:, None] * c_diff
                else:
                    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * SM_SCALE + c_diff
                causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_valid[:, None] & n_valid[None, :]
                if HAS_DOC_MASK:
                    causal_mask = causal_mask & (doc_m[:, None] == doc_n[None, :])
                p = tl.where(causal_mask, tl.math.exp2((qk - lse_m[:, None]) * 1.4426950408889634), 0.0)

                dp = tl.dot(do, tl.trans(v)).to(tl.float32)
                ds = p * (dp - delta_m[:, None])
                if HAS_ROW_ALPHA:
                    dc_row_acc += alpha_m * tl.sum(ds, axis=1)
                    dalpha_acc += tl.sum(ds * c_diff, axis=1)
                else:
                    dc_row_acc += tl.sum(ds, axis=1)
                dq_acc += tl.dot((ds * SM_SCALE).to(k.dtype), k)

        dq_ptrs = dQ + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        tl.store(dq_ptrs, dq_acc.to(dQ.dtype.element_ty), mask=m_valid[:, None])
        tl.store(dC_row + vec_offset, dc_row_acc, mask=m_valid)
        if HAS_ROW_ALPHA:
            tl.store(dAlpha + vec_offset, dalpha_acc, mask=m_valid)

    @triton.jit
    def _fox_bwd_dkv_dc_grouped_kernel(
        Q, K, V, C, Alpha, LSE, Delta, dO, dK, dV, dC_row, dC_out, Doc, LastMBlk,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_cb, stride_ch, stride_cm,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_dkb, stride_dkh, stride_dkn, stride_dkd,
        stride_dvb, stride_dvh, stride_dvn, stride_dvd,
        stride_db, stride_dm,
        stride_lb, stride_lh, stride_ln,
        HAS_DOC_MASK: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
        H_KV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        SEQ_LEN,
        SM_SCALE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Native GQA-Grouped FoX Backward dK / dV / dC Kernel on Grid `(num_n_blocks, B * H_KV)`.
        Loads `(K, V)` ONCE per KV head, accumulates `dK` and `dV` in registers across all `GROUP_SIZE`
        query heads, fuses `dC = dC_row + dC_col` per query head, and writes directly to `(B, H_KV, T, D)`
        with zero `(B, H_Q, T, D)` temporary expansion buffers.
        """
        pid_n = tl.program_id(0)
        pid_bkv = tl.program_id(1)
        b_idx = pid_bkv // H_KV
        hkv_idx = pid_bkv % H_KV

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        n_valid = offs_n < SEQ_LEN

        k_ptrs = K + b_idx * stride_kb + hkv_idx * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V + b_idx * stride_vb + hkv_idx * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=n_valid[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)

        if HAS_DOC_MASK:
            doc_n = tl.load(Doc + b_idx * stride_db + offs_n * stride_dm, mask=n_valid, other=0).to(tl.int32)
            doc_n_max = tl.max(tl.where(n_valid, doc_n, -1), axis=0)

        dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        start_m_base = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
        for g_idx in range(0, GROUP_SIZE):
            hq_idx = hkv_idx * GROUP_SIZE + g_idx
            n_vec_offset = b_idx * stride_cb + hq_idx * stride_ch + offs_n * stride_cm
            c_n = tl.load(C + n_vec_offset, mask=n_valid, other=0.0).to(tl.float32)
            c_n_min = tl.min(tl.where(n_valid, c_n, 1.0e20), axis=0)
            dc_col_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

            last_m_blk = tl.load(LastMBlk + b_idx * stride_lb + hq_idx * stride_lh + pid_n * stride_ln)
            end_m = tl.minimum(SEQ_LEN, (last_m_blk + 1) * BLOCK_M)
            for start_m in range(start_m_base, end_m, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                m_valid = offs_m < SEQ_LEN
                m_vec_offset = b_idx * stride_cb + hq_idx * stride_ch + offs_m * stride_cm

                c_m = tl.load(C + m_vec_offset, mask=m_valid, other=0.0).to(tl.float32)
                c_m_max = tl.max(tl.where(m_valid, c_m, -1.0e20), axis=0)
                diff_max = c_m_max - c_n_min
                if HAS_ROW_ALPHA:
                    alpha_m = tl.load(Alpha + m_vec_offset, mask=m_valid, other=1.0).to(tl.float32)
                    alpha_m_min = tl.min(tl.where(m_valid, alpha_m, 1.0e20), axis=0)
                    alpha_m_max = tl.max(tl.where(m_valid, alpha_m, 0.0), axis=0)
                    decay_bound = tl.where(diff_max <= 0.0, alpha_m_min * diff_max, alpha_m_max * diff_max)
                else:
                    decay_bound = diff_max

                is_boundary = start_m < ((pid_n + 1) * BLOCK_N)
                run_tile = is_boundary | (decay_bound > PRUNE_THRESH)
                if HAS_DOC_MASK:
                    doc_m = tl.load(Doc + b_idx * stride_db + offs_m * stride_dm, mask=m_valid, other=0).to(tl.int32)
                    doc_m_min = tl.min(tl.where(m_valid, doc_m, 2147483647), axis=0)
                    run_tile = run_tile & (doc_n_max >= doc_m_min)

                if run_tile:
                    q_ptrs = Q + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
                    do_ptrs = dO + b_idx * stride_dob + hq_idx * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod

                    q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)
                    do = tl.load(do_ptrs, mask=m_valid[:, None], other=0.0)
                    lse_m = tl.load(LSE + m_vec_offset, mask=m_valid, other=0.0).to(tl.float32)
                    delta_m = tl.load(Delta + m_vec_offset, mask=m_valid, other=0.0).to(tl.float32)

                    if HAS_ROW_ALPHA:
                        decay_mn = alpha_m[:, None] * (c_m[:, None] - c_n[None, :])
                    else:
                        decay_mn = c_m[:, None] - c_n[None, :]
                    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * SM_SCALE + decay_mn
                    causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_valid[:, None] & n_valid[None, :]
                    if HAS_DOC_MASK:
                        causal_mask = causal_mask & (doc_m[:, None] == doc_n[None, :])
                    p = tl.where(causal_mask, tl.math.exp2((qk - lse_m[:, None]) * 1.4426950408889634), 0.0)

                    dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                    dp = tl.dot(do, tl.trans(v)).to(tl.float32)
                    ds = p * (dp - delta_m[:, None])
                    if HAS_ROW_ALPHA:
                        dc_col_acc -= tl.sum(ds * alpha_m[:, None], axis=0)
                    else:
                        dc_col_acc -= tl.sum(ds, axis=0)
                    dk_acc += tl.dot(tl.trans((ds * SM_SCALE).to(q.dtype)), q)

            dc_row_n = tl.load(dC_row + n_vec_offset, mask=n_valid, other=0.0).to(tl.float32)
            tl.store(dC_out + n_vec_offset, dc_row_n + dc_col_acc, mask=n_valid)

        dk_ptrs = dK + b_idx * stride_dkb + hkv_idx * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd
        dv_ptrs = dV + b_idx * stride_dvb + hkv_idx * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd
        tl.store(dk_ptrs, dk_acc.to(dK.dtype.element_ty), mask=n_valid[:, None])
        tl.store(dv_ptrs, dv_acc.to(dV.dtype.element_ty), mask=n_valid[:, None])


def _compute_fox_tile_bounds(
    c_f: torch.Tensor,
    doc_c: torch.Tensor,
    alpha_c: torch.Tensor,
    stride_db: int,
    stride_dm: int,
    has_doc_mask: bool,
    has_row_alpha: bool,
    prune_thresh: float,
    block_m: int,
    block_n: int,
    compute_last_m: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, h_q, seq_len = c_f.shape
    num_m_blocks = triton.cdiv(seq_len, block_m)
    num_n_blocks = triton.cdiv(seq_len, block_n)
    first_n_blk = torch.empty((bsz, h_q, num_m_blocks), device=c_f.device, dtype=torch.int32)
    last_m_blk = (
        torch.empty((bsz, h_q, num_n_blocks), device=c_f.device, dtype=torch.int32)
        if compute_last_m
        else None
    )
    last_arg = last_m_blk if last_m_blk is not None else first_n_blk

    if seq_len <= 2048:
        block_t = max(64, block_m, block_n, triton.next_power_of_2(seq_len))
        num_m_pad = block_t // block_m
        num_n_pad = block_t // block_n
        num_warps = 8 if block_t >= 1024 else 4
        _fox_bounds_fast_kernel[(bsz * h_q,)](
            c_f, alpha_c, doc_c, first_n_blk, last_arg,
            c_f.stride(0), c_f.stride(1), c_f.stride(2),
            stride_db, stride_dm,
            first_n_blk.stride(0), first_n_blk.stride(1), first_n_blk.stride(2),
            last_arg.stride(0), last_arg.stride(1), last_arg.stride(2),
            HAS_DOC_MASK=has_doc_mask,
            HAS_ROW_ALPHA=has_row_alpha,
            COMPUTE_LAST_M=compute_last_m,
            PRUNE_THRESH=float(prune_thresh),
            H_Q=h_q,
            SEQ_LEN=seq_len,
            NUM_M_BLOCKS=num_m_blocks,
            NUM_N_BLOCKS=num_n_blocks,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_T=block_t,
            NUM_M_PAD=num_m_pad,
            NUM_N_PAD=num_n_pad,
            num_warps=num_warps,
        )
        return first_n_blk, last_m_blk

    c_m_max = torch.empty((bsz, h_q, num_m_blocks), device=c_f.device, dtype=torch.float32)
    c_n_min = torch.empty((bsz, h_q, num_n_blocks), device=c_f.device, dtype=torch.float32)
    alpha_m_min = torch.empty((bsz, h_q, num_m_blocks), device=c_f.device, dtype=torch.float32) if has_row_alpha else c_m_max
    alpha_m_max = torch.empty((bsz, h_q, num_m_blocks), device=c_f.device, dtype=torch.float32) if has_row_alpha else c_m_max
    doc_m_min = torch.empty((bsz, h_q, num_m_blocks), device=c_f.device, dtype=torch.int32) if has_doc_mask else first_n_blk
    doc_n_max = torch.empty((bsz, h_q, num_n_blocks), device=c_f.device, dtype=torch.int32) if has_doc_mask else first_n_blk

    _fox_m_stats_kernel[(num_m_blocks, bsz * h_q)](
        c_f, alpha_c, doc_c, c_m_max, alpha_m_min, alpha_m_max, doc_m_min,
        c_f.stride(0), c_f.stride(1), c_f.stride(2),
        stride_db, stride_dm,
        c_m_max.stride(0), c_m_max.stride(1), c_m_max.stride(2),
        HAS_DOC_MASK=has_doc_mask,
        HAS_ROW_ALPHA=has_row_alpha,
        H_Q=h_q,
        SEQ_LEN=seq_len,
        BLOCK_M=block_m,
        num_warps=2,
    )
    _fox_n_stats_kernel[(num_n_blocks, bsz * h_q)](
        c_f, doc_c, c_n_min, doc_n_max,
        c_f.stride(0), c_f.stride(1), c_f.stride(2),
        stride_db, stride_dm,
        c_n_min.stride(0), c_n_min.stride(1), c_n_min.stride(2),
        HAS_DOC_MASK=has_doc_mask,
        H_Q=h_q,
        SEQ_LEN=seq_len,
        BLOCK_N=block_n,
        num_warps=2,
    )
    tile_m, tile_n = 32, 64
    _fox_first_n_tiled_kernel[(triton.cdiv(num_m_blocks, tile_m), bsz * h_q)](
        c_m_max, c_n_min, alpha_m_min, alpha_m_max, doc_m_min, doc_n_max, first_n_blk,
        c_m_max.stride(0), c_m_max.stride(1), c_m_max.stride(2),
        c_n_min.stride(0), c_n_min.stride(1), c_n_min.stride(2),
        HAS_DOC_MASK=has_doc_mask,
        HAS_ROW_ALPHA=has_row_alpha,
        PRUNE_THRESH=float(prune_thresh),
        H_Q=h_q,
        NUM_M_BLOCKS=num_m_blocks,
        NUM_N_BLOCKS=num_n_blocks,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        TILE_M=tile_m,
        TILE_N=tile_n,
        num_warps=4,
    )
    if compute_last_m:
        assert last_m_blk is not None
        last_tile_m, last_tile_n = 64, 32
        _fox_last_m_tiled_kernel[(triton.cdiv(num_n_blocks, last_tile_n), bsz * h_q)](
            c_m_max, c_n_min, alpha_m_min, alpha_m_max, doc_m_min, doc_n_max, last_m_blk,
            c_m_max.stride(0), c_m_max.stride(1), c_m_max.stride(2),
            c_n_min.stride(0), c_n_min.stride(1), c_n_min.stride(2),
            HAS_DOC_MASK=has_doc_mask,
            HAS_ROW_ALPHA=has_row_alpha,
            PRUNE_THRESH=float(prune_thresh),
            H_Q=h_q,
            NUM_M_BLOCKS=num_m_blocks,
            NUM_N_BLOCKS=num_n_blocks,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            TILE_M=last_tile_m,
            TILE_N=last_tile_n,
            num_warps=4,
        )
    return first_n_blk, last_m_blk


def _launch_fox_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    c_f: torch.Tensor,
    doc_or_dummy: torch.Tensor,
    alpha_or_dummy: torch.Tensor,
    has_doc_mask: bool,
    has_row_alpha: bool,
    prune_thresh: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    c_f = c_f.contiguous()
    if has_doc_mask:
        doc_c = doc_or_dummy.contiguous()
        stride_db, stride_dm = doc_c.stride(0), doc_c.stride(1)
    else:
        doc_c = c_f
        stride_db, stride_dm = 0, 0
    alpha_c = alpha_or_dummy.contiguous() if has_row_alpha else c_f

    bsz, h_q, seq_len, head_dim = q.shape
    h_kv = k.shape[1]
    group_size = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(head_dim)
    (block_m, block_n, num_warps, fwd_stages), _, _ = _select_fox_kernel_configs(q.device, head_dim)

    first_n_blk, _ = _compute_fox_tile_bounds(
        c_f, doc_c, alpha_c, stride_db, stride_dm,
        has_doc_mask=has_doc_mask,
        has_row_alpha=has_row_alpha,
        prune_thresh=prune_thresh,
        block_m=block_m,
        block_n=block_n,
        compute_last_m=False,
    )

    out = torch.empty_like(q)
    lse = torch.empty((bsz, h_q, seq_len), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(seq_len, block_m), bsz * h_q)
    _fox_fwd_kernel[grid](
        q, k, v, c_f, alpha_c, out, lse, doc_c, first_n_blk,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        c_f.stride(0), c_f.stride(1), c_f.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        stride_db, stride_dm,
        first_n_blk.stride(0), first_n_blk.stride(1), first_n_blk.stride(2),
        HAS_DOC_MASK=has_doc_mask,
        HAS_ROW_ALPHA=has_row_alpha,
        PRUNE_THRESH=float(prune_thresh),
        H_Q=h_q,
        GROUP_SIZE=group_size,
        SEQ_LEN=seq_len,
        SM_SCALE=sm_scale,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=fwd_stages,
    )
    return out, lse


def _launch_fox_bwd(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    c_f: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    doc_or_dummy: torch.Tensor,
    alpha_or_dummy: torch.Tensor,
    has_doc_mask: bool,
    has_row_alpha: bool,
    prune_thresh: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    do = do.contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    c_f = c_f.contiguous()
    out = out.contiguous()
    lse = lse.contiguous()
    if has_doc_mask:
        doc_c = doc_or_dummy.contiguous()
        stride_db, stride_dm = doc_c.stride(0), doc_c.stride(1)
    else:
        doc_c = c_f
        stride_db, stride_dm = 0, 0
    alpha_c = alpha_or_dummy.contiguous() if has_row_alpha else c_f

    bsz, h_q, seq_len, head_dim = q.shape
    h_kv = k.shape[1]
    group_size = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(head_dim)
    _, (dq_bm, dq_bn, dq_warps, dq_stages), (dkv_bm, dkv_bn, dkv_warps, dkv_stages) = _select_fox_kernel_configs(
        q.device, head_dim
    )

    first_n_blk, last_m_blk = _compute_fox_tile_bounds(
        c_f, doc_c, alpha_c, stride_db, stride_dm,
        has_doc_mask=has_doc_mask,
        has_row_alpha=has_row_alpha,
        prune_thresh=prune_thresh,
        block_m=dq_bm,
        block_n=dq_bn,
        compute_last_m=True,
    )
    if (dkv_bm, dkv_bn) != (dq_bm, dq_bn):
        _, last_m_blk = _compute_fox_tile_bounds(
            c_f, doc_c, alpha_c, stride_db, stride_dm,
            has_doc_mask=has_doc_mask,
            has_row_alpha=has_row_alpha,
            prune_thresh=prune_thresh,
            block_m=dkv_bm,
            block_n=dkv_bn,
            compute_last_m=True,
        )
    assert last_m_blk is not None

    delta = torch.empty((bsz, h_q, seq_len), device=q.device, dtype=torch.float32)
    _fox_bwd_preprocess_delta_kernel[(triton.cdiv(seq_len, 64), bsz * h_q)](
        out, do, delta,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        delta.stride(0), delta.stride(1), delta.stride(2),
        H_Q=h_q,
        SEQ_LEN=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=64,
        num_warps=4,
    )

    dq = torch.empty_like(q)
    dc = torch.empty_like(c_f)
    dalpha = torch.empty_like(c_f) if has_row_alpha else c_f.new_empty((0,))

    _fox_bwd_dq_kernel[(triton.cdiv(seq_len, dq_bm), bsz * h_q)](
        q, k, v, c_f, alpha_c, lse, delta, do, dq, dc, dalpha if has_row_alpha else dc, doc_c, first_n_blk,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        c_f.stride(0), c_f.stride(1), c_f.stride(2),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        stride_db, stride_dm,
        first_n_blk.stride(0), first_n_blk.stride(1), first_n_blk.stride(2),
        HAS_DOC_MASK=has_doc_mask,
        HAS_ROW_ALPHA=has_row_alpha,
        PRUNE_THRESH=float(prune_thresh),
        H_Q=h_q,
        GROUP_SIZE=group_size,
        SEQ_LEN=seq_len,
        SM_SCALE=sm_scale,
        HEAD_DIM=head_dim,
        BLOCK_M=dq_bm,
        BLOCK_N=dq_bn,
        num_warps=dq_warps,
        num_stages=dq_stages,
    )

    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _fox_bwd_dkv_dc_grouped_kernel[(triton.cdiv(seq_len, dkv_bn), bsz * h_kv)](
        q, k, v, c_f, alpha_c, lse, delta, do, dk, dv, dc, dc, doc_c, last_m_blk,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        c_f.stride(0), c_f.stride(1), c_f.stride(2),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
        dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
        stride_db, stride_dm,
        last_m_blk.stride(0), last_m_blk.stride(1), last_m_blk.stride(2),
        HAS_DOC_MASK=has_doc_mask,
        HAS_ROW_ALPHA=has_row_alpha,
        PRUNE_THRESH=float(prune_thresh),
        H_KV=h_kv,
        GROUP_SIZE=group_size,
        SEQ_LEN=seq_len,
        SM_SCALE=sm_scale,
        HEAD_DIM=head_dim,
        BLOCK_M=dkv_bm,
        BLOCK_N=dkv_bn,
        num_warps=dkv_warps,
        num_stages=dkv_stages,
    )
    return dq, dk, dv, dc, dalpha


_HAS_FOX_CUSTOM_OP = False
if HAS_TRITON and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    try:
        @torch.library.custom_op("diffloop::fox_fwd_v3", mutates_args=())
        def _fox_fwd_custom_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            c_f: torch.Tensor,
            doc_or_dummy: torch.Tensor,
            alpha_or_dummy: torch.Tensor,
            has_doc_mask: bool,
            has_row_alpha: bool,
            prune_thresh: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _launch_fox_fwd(
                q, k, v, c_f, doc_or_dummy, alpha_or_dummy, has_doc_mask, has_row_alpha, prune_thresh
            )

        @_fox_fwd_custom_op.register_fake
        def _(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            c_f: torch.Tensor,
            doc_or_dummy: torch.Tensor,
            alpha_or_dummy: torch.Tensor,
            has_doc_mask: bool,
            has_row_alpha: bool,
            prune_thresh: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                q.new_empty(q.shape),
                q.new_empty((q.shape[0], q.shape[1], q.shape[2]), dtype=torch.float32),
            )

        @torch.library.custom_op("diffloop::fox_bwd_v3", mutates_args=())
        def _fox_bwd_custom_op(
            do: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            c_f: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            doc_or_dummy: torch.Tensor,
            alpha_or_dummy: torch.Tensor,
            has_doc_mask: bool,
            has_row_alpha: bool,
            prune_thresh: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _launch_fox_bwd(
                do, q, k, v, c_f, out, lse, doc_or_dummy, alpha_or_dummy, has_doc_mask, has_row_alpha, prune_thresh
            )

        @_fox_bwd_custom_op.register_fake
        def _(
            do: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            c_f: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            doc_or_dummy: torch.Tensor,
            alpha_or_dummy: torch.Tensor,
            has_doc_mask: bool,
            has_row_alpha: bool,
            prune_thresh: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            dalpha = c_f.new_empty(c_f.shape) if has_row_alpha else c_f.new_empty((0,))
            return (
                q.new_empty(q.shape),
                k.new_empty(k.shape),
                v.new_empty(v.shape),
                c_f.new_empty(c_f.shape),
                dalpha,
            )

        def _fox_setup_context(ctx, inputs, output) -> None:
            q, k, v, c_f, doc_or_dummy, alpha_or_dummy, has_doc_mask, has_row_alpha, prune_thresh = inputs
            out, lse = output
            ctx.save_for_backward(q, k, v, c_f, out, lse, doc_or_dummy, alpha_or_dummy)
            ctx.has_doc_mask = bool(has_doc_mask)
            ctx.has_row_alpha = bool(has_row_alpha)
            ctx.prune_thresh = float(prune_thresh)

        def _fox_autograd_bwd(ctx, do: torch.Tensor, _dlse: torch.Tensor):
            q, k, v, c_f, out, lse, doc_or_dummy, alpha_or_dummy = ctx.saved_tensors
            dq, dk, dv, dc, dalpha = _fox_bwd_custom_op(
                do,
                q,
                k,
                v,
                c_f,
                out,
                lse,
                doc_or_dummy,
                alpha_or_dummy,
                ctx.has_doc_mask,
                ctx.has_row_alpha,
                ctx.prune_thresh,
            )
            return dq, dk, dv, dc, None, (dalpha if ctx.has_row_alpha else None), None, None, None

        _fox_fwd_custom_op.register_autograd(_fox_autograd_bwd, setup_context=_fox_setup_context)
        _HAS_FOX_CUSTOM_OP = True
    except Exception:
        _HAS_FOX_CUSTOM_OP = False


class _TritonFoXAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        c: torch.Tensor,
        doc_ids: torch.Tensor | None,
        row_alpha: torch.Tensor | None,
    ) -> torch.Tensor:
        c_f = c.contiguous().float()
        has_doc_mask = doc_ids is not None
        has_row_alpha = row_alpha is not None
        dummy = c_f.detach().view(-1)[:1]
        doc_arg = doc_ids.to(dtype=torch.int32).contiguous() if has_doc_mask and doc_ids is not None else dummy
        alpha_arg = row_alpha.contiguous().float() if has_row_alpha and row_alpha is not None else dummy
        prune_thresh = float(FOX_PRUNE_THRESH)
        out, lse = _launch_fox_fwd(
            q, k, v, c_f, doc_arg, alpha_arg, has_doc_mask, has_row_alpha, prune_thresh
        )
        ctx.save_for_backward(q, k, v, c_f, out, lse, doc_arg, alpha_arg)
        ctx.has_doc_mask = has_doc_mask
        ctx.has_row_alpha = has_row_alpha
        ctx.prune_thresh = prune_thresh
        ctx.c_dtype = c.dtype
        ctx.alpha_dtype = row_alpha.dtype if row_alpha is not None else c.dtype
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, c_f, out, lse, doc_arg, alpha_arg = ctx.saved_tensors
        dq, dk, dv, dc, dalpha = _launch_fox_bwd(
            do,
            q,
            k,
            v,
            c_f,
            out,
            lse,
            doc_arg,
            alpha_arg,
            ctx.has_doc_mask,
            ctx.has_row_alpha,
            ctx.prune_thresh,
        )
        return (
            dq,
            dk,
            dv,
            dc.to(dtype=ctx.c_dtype),
            None,
            (dalpha.to(dtype=ctx.alpha_dtype) if ctx.has_row_alpha else None),
        )


@torch.compiler.disable
def _triton_fox_attn_disabled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cum_forget_c: torch.Tensor,
    doc_ids: torch.Tensor | None,
    row_alpha: torch.Tensor | None,
) -> torch.Tensor:
    return _TritonFoXAttnFn.apply(q, k, v, cum_forget_c, doc_ids, row_alpha)


def fox_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cum_forget_c: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    row_alpha: torch.Tensor | None = None,
    prefer_triton: bool = True,
) -> torch.Tensor:
    head_dim = q.shape[-1]
    can_use_triton = (
        prefer_triton
        and HAS_TRITON
        and q.is_cuda
        and head_dim in {16, 32, 64, 128}
        and q.dtype in {torch.float16, torch.bfloat16}
    )
    if can_use_triton:
        if _HAS_FOX_CUSTOM_OP:
            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()
            c_f = cum_forget_c.float().contiguous()
            has_doc = doc_ids is not None
            has_alpha = row_alpha is not None
            if has_alpha:
                assert row_alpha is not None
                if row_alpha.shape != c_f.shape:
                    raise ValueError(f"row_alpha shape {tuple(row_alpha.shape)} must match cum_forget_c {tuple(c_f.shape)}")
            dummy = c_f.detach().reshape(-1)[:1]
            doc_arg = doc_ids.to(dtype=torch.int32).contiguous() if has_doc and doc_ids is not None else dummy
            alpha_arg = row_alpha.float().contiguous() if has_alpha and row_alpha is not None else dummy
            out, _ = _fox_fwd_custom_op(
                q_c, k_c, v_c, c_f, doc_arg, alpha_arg, has_doc, has_alpha, float(FOX_PRUNE_THRESH)
            )
            return out
        return _triton_fox_attn_disabled(q, k, v, cum_forget_c, doc_ids, row_alpha)
    return fox_attention_ref(q, k, v, cum_forget_c, doc_ids=doc_ids, row_alpha=row_alpha)


if HAS_TRITON:
    @triton.jit
    def _scan_add_f32(a, b):
        return a + b

    @triton.jit
    def _cumsum_last_dim_kernel(
        X,
        Y,
        stride_xr,
        stride_yr,
        SEQ_LEN: tl.constexpr,
        BLOCK_T: tl.constexpr,
        REVERSE: tl.constexpr,
    ):
        row = tl.program_id(0)
        t_arange = tl.arange(0, BLOCK_T)
        mask = t_arange < SEQ_LEN
        offs = (SEQ_LEN - 1 - t_arange) if REVERSE else t_arange
        vals = tl.load(X + row * stride_xr + offs, mask=mask, other=0.0).to(tl.float32)
        scanned = tl.associative_scan(vals, axis=0, combine_fn=_scan_add_f32)
        tl.store(Y + row * stride_yr + offs, scanned, mask=mask)


def _run_fast_cumsum_last(x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    seq_len = x.shape[-1]
    if HAS_TRITON and x.is_cuda and 1 <= seq_len <= 8192:
        xc = x.contiguous()
        flat = xc.view(-1, seq_len)
        out = torch.empty(flat.shape, device=x.device, dtype=torch.float32)
        block_t = max(16, triton.next_power_of_2(seq_len))
        num_warps = 8 if block_t >= 2048 else (4 if block_t >= 512 else 2)
        _cumsum_last_dim_kernel[(flat.shape[0],)](
            flat,
            out,
            flat.stride(0),
            out.stride(0),
            SEQ_LEN=seq_len,
            BLOCK_T=block_t,
            REVERSE=reverse,
            num_warps=num_warps,
        )
        return out.view(xc.shape).to(dtype=x.dtype)
    if reverse:
        return torch.cumsum(x.flip(-1), dim=-1).flip(-1)
    return torch.cumsum(x, dim=-1)


_HAS_CUMSUM_CUSTOM_OP = False
if hasattr(torch.library, "custom_op"):
    try:
        @torch.library.custom_op("diffloop::fox_cumsum_last", mutates_args=())
        def _fox_cumsum_custom_op(x: torch.Tensor) -> torch.Tensor:
            return _run_fast_cumsum_last(x, reverse=False)

        @_fox_cumsum_custom_op.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x.contiguous())

        @torch.library.custom_op("diffloop::fox_rev_cumsum_last", mutates_args=())
        def _fox_rev_cumsum_custom_op(grad_y: torch.Tensor) -> torch.Tensor:
            return _run_fast_cumsum_last(grad_y, reverse=True)

        @_fox_rev_cumsum_custom_op.register_fake
        def _(grad_y: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(grad_y.contiguous())

        def _fox_cumsum_bwd(ctx, grad_y: torch.Tensor) -> torch.Tensor:
            return _fox_rev_cumsum_custom_op(grad_y)

        _fox_cumsum_custom_op.register_autograd(_fox_cumsum_bwd)
        _HAS_CUMSUM_CUSTOM_OP = True
    except Exception:
        _HAS_CUMSUM_CUSTOM_OP = False


def fox_cumsum_last_dim(x: torch.Tensor) -> torch.Tensor:
    """
    Zero-graph-break causal prefix sum along `dim=-1` that bypasses PyTorch Inductor's broken
    Windows `SplitScan` Triton codegen at `T >= 2048` while running 1-pass forward & reverse Triton scans.
    """
    if _HAS_CUMSUM_CUSTOM_OP and x.is_cuda:
        return _fox_cumsum_custom_op(x)
    return torch.cumsum(x, dim=-1)
