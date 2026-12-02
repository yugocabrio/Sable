"""Compare full-domain causal tile weights to their explicit MLEs and check split-domain routing."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from zk import ext, gkr, llm, mlepub, model
from zk.ext import gops
from zk.field import P, fred
from zk.proto import Ctx


def _proto(B, S):
    cfg = model.Cfg(L=1, d=256, nh=2, nkv=1, dh=128, dff=384, V=1024)
    sh = llm.Shp(cfg, B, S, 7, 7, 16)
    return llm.Proto(Ctx("verify", None), SimpleNamespace(cfg=cfg, layers=[None]), sh, None, None)


def _pt(rng, n):
    return rng.integers(0, P, size=(4, n), dtype=np.int64)


def _same(a, b):
    return np.array_equal(fred(np.asarray(a, dtype=np.int64)), fred(np.asarray(b, dtype=np.int64)))


@pytest.mark.parametrize(("B", "S"), [(1, 1024), (2, 1024), (1, 2048), (4, 512)])
def test_tile_closed_forms(monkeypatch, B, S):
    monkeypatch.setattr(ext, "CPU", [True])
    rng = np.random.default_rng(B * 7 + S)
    pr = _proto(B, S)
    sh, G = pr.sh, gops(4)
    K, nr = sh.B * sh.ntile, sh.B * sh.nt1
    nt, nrb = (K - 1).bit_length(), max(1, (nr - 1).bit_length())
    ts, ta, tb_, dst, src = pr.tile_ix()
    idx = torch.arange(K)
    rb, rt, rr = _pt(rng, nt), _pt(rng, nt), _pt(rng, nrb)

    # diagonal-tile indicator
    dgt = [1 if a == b else 0 for a, b in sh.tiles] * sh.B
    pos = [s * sh.ntile + j for s in range(sh.B) for j, (a, b) in enumerate(sh.tiles) if a == b]
    full = llm.mle_host(pr.ctx, llm._pad2(torch.tensor(dgt, dtype=torch.int64)), rb)
    assert _same(mlepub.sparse_indicator(rb, pos), full)

    # per-row sums of eq(rb, t), weighted by eq(rr, row)
    c = llm.group_sum(pr.sub_eq(idx, rb), dst, nr)
    ref = G.dot(c, pr.eqt(rr)[:, :nr].contiguous())
    assert _same(pr._tile_row_sum(rb, rr), ref)

    # sum_{t < K} eq(rb, t) eq(rt, t)
    ref = G.dot(pr.sub_eq(idx, rb), pr.eqt(rt)[:, :K].contiguous())
    assert _same(gkr.prefix_eq(rb, K, rt), ref)


def test_split_domain_claims_use_subset_positions(monkeypatch):
    """Trace the weights routed by step_att. With ATT_SPLIT the two domains number their own tiles from zero."""
    monkeypatch.setattr(ext, "CPU", [True])
    monkeypatch.setattr(llm, "ATT_SPLIT", True)
    pr = _proto(2, 512)
    ctx, sh = pr.ctx, pr.sh
    rng = np.random.default_rng(42)
    # Independent position map for each batch sequence and each diagonal/off-diagonal domain.
    domains = {}
    for name, diagonal in (("tiles", False), ("tdiag", True)):
        indices = [s * sh.ntile + k for s in range(sh.B) for k, (a, b) in enumerate(sh.tiles)
                   if (a == b) == diagonal]
        pt = _pt(rng, 14 + (len(indices) - 1).bit_length())
        expected = np.zeros((4, sh.B * sh.ntile), dtype=np.int64)
        expected[:, indices] = llm.eq_host(4, pt[:, 14:], len(indices))
        domains[name] = (pt, expected)

    def route_virtual_claims(dom, routes):
        pt, _ = domains[dom.name.rsplit(".", 1)[-1]]
        # Broadcast the same tile point to the P, M and acc columns, as the real domain verifier does.
        for col in dom.cols:
            if col.name in ("mask", "diag"):
                continue
            routes[col.name](pt[:, 7:] if col.name.startswith("M") else pt, np.zeros((4, 1), dtype=np.int64))

    row_weights, product_weights = [], []
    monkeypatch.setattr(ctx, "run_domain", route_virtual_claims)
    monkeypatch.setattr(pr, "m_claims", lambda l, g, px, weights, v: row_weights.append(weights))
    monkeypatch.setattr(pr, "nd_product", lambda l, g: product_weights.extend(s[1] for s in pr._pdom[l, g]))
    monkeypatch.setattr(pr, "acc_reduce", lambda *args: None)
    monkeypatch.setattr(ctx, "open", lambda *args: None)
    pr.step_att(0, [0])

    for weights in (row_weights, product_weights):
        assert len(weights) == 2
        for actual, (_, expected) in zip(weights, domains.values()):
            assert isinstance(actual, torch.Tensor)
            assert _same(actual, expected)
    assert not pr._whole_tile_list(range(sh.ntile - 1, -1, -1))
