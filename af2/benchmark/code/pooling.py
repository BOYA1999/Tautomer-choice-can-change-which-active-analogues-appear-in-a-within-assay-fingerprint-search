"""Fingerprint pooling over an enumerated tautomer family."""
from __future__ import annotations

import numpy as np

import retrieval as R


def build_pooled(fam_packed: np.ndarray, dim: int, K: int, n_fam: np.ndarray,
                 method: str, seed: int = 7, chunk: int = 6000) -> np.ndarray:
    """Return an (N, dim) float32 library fingerprint matrix.

    method: 'union' | 'majority' | 'medoid' | 'random_member' | 'canonical'
    """
    N, Kmax, _ = fam_packed.shape
    kk = min(K, Kmax)
    nb = (dim + 7) // 8
    out = np.zeros((N, dim), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        n = e - s
        fc = R.unpack(fam_packed[s:e].reshape(-1, nb), dim).reshape(n, Kmax, dim)
        k_eff = np.clip(np.minimum(n_fam[s:e], kk), 1, None).astype(np.int64)
        if method == 'canonical':
            out[s:e] = fc[:, 0, :]
        elif method == 'union':
            out[s:e] = (fc[:, :kk, :].max(1) > 0).astype(np.float32)
        elif method == 'majority':
            cnt = fc[:, :kk, :].sum(1)
            out[s:e] = (cnt > (k_eff[:, None] / 2.0)).astype(np.float32)
        elif method == 'random_member':
            idx = np.array([rng.integers(1, max(k, 2)) if k > 1 else 0 for k in k_eff], dtype=np.int64)
            idx = np.minimum(idx, k_eff - 1)
            out[s:e] = fc[np.arange(n), idx, :]
        elif method == 'medoid':
            norms = fc[:, :kk, :].sum(2)
            S = np.zeros((n, kk, kk), dtype=np.float32)
            for a in range(kk):
                for b in range(a + 1, kk):
                    inter = (fc[:, a, :] * fc[:, b, :]).sum(1)
                    sim = inter / np.maximum(norms[:, a] + norms[:, b] - inter, 1e-9)
                    S[:, a, b] = sim
                    S[:, b, a] = sim
            valid = np.arange(kk)[None, :] < k_eff[:, None]
            S = S * valid[:, None, :]
            mean_sim = S.sum(2) / np.maximum(valid.sum(1, keepdims=True), 1)
            mean_sim[~valid] = -1.0
            best = mean_sim.argmax(1)
            out[s:e] = fc[np.arange(n), best, :]
        else:
            raise ValueError(method)
    return out
