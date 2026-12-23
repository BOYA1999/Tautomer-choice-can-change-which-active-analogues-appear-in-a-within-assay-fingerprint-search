"""Evaluate inclusive and exclusive ranks, truncated reciprocal rank and scaffold recovery."""
from __future__ import annotations

import numpy as np

BLOCK = 20000
QCHUNK = 500


def unpack(packed: np.ndarray, dim: int) -> np.ndarray:
    return np.unpackbits(np.ascontiguousarray(packed), axis=1)[:, :dim].astype(np.float32)


def run_retrieval(Qf: np.ndarray, Lf: np.ndarray, true_idx: np.ndarray, valid: np.ndarray,
                  topk: int = 10, max_queries: int | None = None, seed: int = 0,
                  scaffold_lib: np.ndarray | None = None, scaffold_q: np.ndarray | None = None,
                  qn: np.ndarray | None = None, ln: np.ndarray | None = None,
                  return_top: bool = True, check_boundary: bool = False):
    rng = np.random.default_rng(seed)
    qsel = np.where(valid > 0)[0]
    if max_queries is not None and len(qsel) > max_queries:
        qsel = np.sort(rng.choice(qsel, size=max_queries, replace=False))

    Q = np.ascontiguousarray(Qf[qsel])
    nq = Q.shape[0]
    qn_all = Q.sum(1) if qn is None else qn[qsel]
    T = np.ascontiguousarray(Lf[true_idx[qsel]])
    ln_all = Lf.sum(1) if ln is None else ln
    t_norm = ln_all[true_idx[qsel]]
    inter_t = (Q * T).sum(1)
    sim_true = inter_t / np.maximum(qn_all + t_norm - inter_t, 1e-9)

    n_greater = np.zeros(nq, dtype=np.int64)
    n_equal = np.zeros(nq, dtype=np.int64)
    best_other = np.full(nq, -1.0, dtype=np.float32)
    kk = topk
    tk_idx = np.full((nq, kk), -1, dtype=np.int64)
    tk_sim = np.full((nq, kk), -1.0, dtype=np.float32)
    if check_boundary:
        cutoff_tied = np.zeros(nq, dtype=bool)

    nlib = Lf.shape[0]
    for qs in range(0, nq, QCHUNK):
        qe = min(qs + QCHUNK, nq)
        Qb = Q[qs:qe]
        an = qn_all[qs:qe]
        st = sim_true[qs:qe].copy()
        gt = np.zeros(qe - qs, dtype=np.int64)
        eq = np.zeros(qe - qs, dtype=np.int64)
        bo = np.full(qe - qs, -1.0, dtype=np.float32)
        s_top = np.full((qe - qs, kk), -1.0, dtype=np.float32)
        i_top = np.full((qe - qs, kk), -1, dtype=np.int64)
        if check_boundary:
            best_omitted = np.full(qe - qs, -1.0, dtype=np.float32)
            local_rows = np.arange(qe - qs)[:, None]
        own = true_idx[qsel[qs:qe]]
        for ls in range(0, nlib, BLOCK):
            le = min(ls + BLOCK, nlib)
            Lb = Lf[ls:le]
            bn = ln_all[ls:le]
            inter = Qb @ Lb.T
            sim = inter / np.maximum(an[:, None] + bn[None, :] - inter, 1e-9)
            own_in = (own >= ls) & (own < le)
            if own_in.any():
                rows = np.where(own_in)[0]
                # use the block value itself so ties are compared exactly
                st[rows] = sim[rows, own[rows] - ls]
                sim[rows, own[rows] - ls] = -1.0
            gt += (sim > st[:, None]).sum(1)
            eq += (sim == st[:, None]).sum(1)
            bo = np.maximum(bo, sim.max(1))
            block_k = min(kk, le - ls)
            part = np.argpartition(-sim, block_k - 1, axis=1)[:, :block_k]
            part_sim = np.take_along_axis(sim, part, axis=1)
            cand_sim = np.concatenate([s_top, part_sim], axis=1)
            cand_idx = np.concatenate([i_top, part + ls], axis=1)
            ordr = np.argsort(-cand_sim, axis=1)[:, :kk]
            s_top = np.take_along_axis(cand_sim, ordr, axis=1)
            i_top = np.take_along_axis(cand_idx, ordr, axis=1)
            if check_boundary:
                # An omitted item was discarded either within this block or when merging blocks.
                sim[local_rows, part] = -1.0
                cand_sim[local_rows, ordr] = -1.0
                best_omitted = np.maximum(best_omitted, np.maximum(sim.max(1), cand_sim.max(1)))
        n_greater[qs:qe] = gt
        n_equal[qs:qe] = eq
        best_other[qs:qe] = bo
        tk_idx[qs:qe] = i_top
        tk_sim[qs:qe] = s_top
        if check_boundary:
            cutoff_tied[qs:qe] = (s_top[:, -1] >= 0) & (s_top[:, -1] == best_omitted)
        sim_true[qs:qe] = st

    out = {
        'qidx': qsel,
        'rank_inclusive': (1 + n_greater).astype(np.int32),
        'rank_exclusive': (1 + n_greater + n_equal).astype(np.int32),
        'n_equal': n_equal.astype(np.int32),
        'sim_true': sim_true.astype(np.float32),
        'best_other': best_other,
    }
    if return_top:
        out['top_idx'] = tk_idx
        out['top_sim'] = tk_sim
    if check_boundary:
        out['cutoff_tied'] = cutoff_tied
    if scaffold_lib is not None and scaffold_q is not None:
        hits = np.zeros(nq, dtype=np.float32)
        for k in range(kk):
            idxk = tk_idx[:, k]
            ok = idxk >= 0
            same = np.zeros(nq, dtype=bool)
            same[ok] = scaffold_lib[idxk[ok]] == scaffold_q[qsel[ok]]
            hits += same.astype(np.float32)
        uniq, counts = np.unique(scaffold_lib, return_counts=True)
        lut = dict(zip(uniq.tolist(), counts.tolist()))
        avail = np.array([lut.get(int(s), 0) for s in scaffold_q[qsel]], dtype=np.float32)
        out['scaffold_hits'] = hits
        out['scaffold_avail'] = avail
    return out


def _boot_ci(vals, n_boot=400, seed=1):
    rng = np.random.default_rng(seed)
    idxs = rng.integers(0, len(vals), (n_boot, len(vals)))
    m = vals[idxs].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(res: dict, ks=(1, 5, 10, 50, 100), n_boot: int = 400, seed: int = 1):
    ri = res['rank_inclusive']
    re_ = res['rank_exclusive']
    n = len(ri)
    s = {'n': int(n)}
    for k in ks:
        s['recall@%d' % k] = float((ri <= k).mean())
        s['recall@%d_excl' % k] = float((re_ <= k).mean())
    s['mrr@10'] = float(np.mean(np.where(re_ <= 10, 1.0 / re_, 0.0)))
    s['median_rank'] = float(np.median(ri))
    s['median_rank_excl'] = float(np.median(re_))
    s['mean_self_sim'] = float(res['sim_true'].mean())
    s['median_self_sim'] = float(np.median(res['sim_true']))
    s['mean_best_other'] = float(res['best_other'].mean())
    s['tie_rate'] = float((res['n_equal'] > 0).mean())
    if 'scaffold_hits' in res:
        avail = res['scaffold_avail']
        denom = np.minimum(avail - 1, 10)
        ok = denom > 0
        if ok.any():
            s['scaffold_r10'] = float((res['scaffold_hits'][ok] / denom[ok]).mean())
            s['scaffold_r10_full'] = float((res['scaffold_hits'][ok]
                                            / (avail[ok] - 1)).mean())
            s['scaffold_n'] = int(ok.sum())
        s['scaffold_p10'] = float(res['scaffold_hits'].mean() / 10.0)
    lo, hi = _boot_ci((ri <= 1).astype(float), n_boot, seed)
    s['recall@1_lo'], s['recall@1_hi'] = lo, hi
    lo, hi = _boot_ci((re_ <= 1).astype(float), n_boot, seed + 1)
    s['recall@1_excl_lo'], s['recall@1_excl_hi'] = lo, hi
    lo, hi = _boot_ci((ri <= 10).astype(float), n_boot, seed + 2)
    s['recall@10_lo'], s['recall@10_hi'] = lo, hi
    return s


def overlap_stats(base_top: dict, qidx, top_idx):
    """Jaccard and number of replaced items versus a canonical top-10 list."""
    js, repl, inter = [], [], []
    for i in range(len(qidx)):
        a = set(base_top.get(int(qidx[i]), set()))
        b = set(int(x) for x in top_idx[i] if x >= 0)
        i_ab = len(a & b)
        inter.append(i_ab)
        js.append(i_ab / max(len(a | b), 1))
        repl.append(max(len(a), len(b)) - i_ab)
    return (float(np.mean(js)), float(np.mean(repl)), float(np.mean(inter)))
