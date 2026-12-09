"""Supervised / semi-supervised multiplex backbones: HAN, SeHGNN, GRAF.

These three replace the self-supervised pair (DMGI, HDMI).  All of them take
labels during training, so the benchmark no longer has to convert an
unsupervised embedding model into a classifier -- the conversion was measured
to erase the method-specific representation (CKA(pre, post) = 0.17-0.46).

Sources (structure followed, code not vendored):
  HAN    : Wang et al., WWW'19, Jhy1993/HAN -- per-metapath propagation +
           semantic-level attention (utils/layers.py, models/gat.py).
  SeHGNN : Yang et al., AAAI'23, ICT-GIMLab/SeHGNN -- precomputed multi-hop
           mean propagation, per-metapath linear projection, transformer
           semantic fusion (hgb/model.py).
  GRAF   : Kesimoglu & Bozdag, Sci Rep'24, bozdaglab/GRAF -- node-level
           (neighbour) attention + association-level attention, network
           fusion into one weighted graph, GCN downstream (GRAF.py).

Documented deviations from the original code, all forced by a CPU-only,
8 GB budget and by our fixed (X, {A_l}) input contract:

  HAN    : the node-level GAT is replaced by GCN propagation inside each
           metapath.  The 4.3M-edge PLP layer makes full-neighbourhood
           attention infeasible in memory; semantic-level attention -- the
           part that fuses layers, and therefore the part that makes this
           backbone different from the others -- is kept exactly.
  SeHGNN : the two-stage feature projection (num_hops*F -> F -> hid) is
           collapsed to num_hops*F -> hid, which keeps the FLOP count and
           the parameter count comparable to the other backbones.
  GRAF   : association attention comes from a GAT trained for a short warm-up
           instead of ten averaged HAN runs; neighbour attention is computed
           on a fixed K-neighbour sample per node (the dense metapath layer
           has ~1k neighbours per node); edges outside the sample receive the
           layer's mean attention.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import GCNLayer, SemanticAttention


# --------------------------------------------------------------------------
# sparse helpers
# --------------------------------------------------------------------------
def sym_norm(adj, add_self=True):
    """D^{-1/2}(A+I)D^{-1/2} in torch sparse, from a raw adjacency."""
    adj = adj.coalesce()
    n = adj.shape[0]
    idx, val = adj.indices(), adj.values()
    if add_self:
        eye = torch.arange(n, device=idx.device)
        idx = torch.cat([idx, torch.stack([eye, eye], 0)], dim=1)
        val = torch.cat([val, torch.ones(n, device=val.device)])
    out = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()
    deg = torch.zeros(n, device=val.device).index_add_(0, out.indices()[0], out.values())
    dinv = deg.clamp_min(1e-12).pow(-0.5)
    i, j = out.indices()
    return torch.sparse_coo_tensor(out.indices(), out.values() * dinv[i] * dinv[j],
                                   (n, n)).coalesce()


def row_norm(adj):
    """D^{-1}(A+I): the mean aggregator SeHGNN propagates with."""
    adj = adj.coalesce()
    n = adj.shape[0]
    idx, val = adj.indices(), adj.values()
    eye = torch.arange(n, device=idx.device)
    idx = torch.cat([idx, torch.stack([eye, eye], 0)], dim=1)
    val = torch.cat([val, torch.ones(n, device=val.device)])
    out = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()
    deg = torch.zeros(n, device=val.device).index_add_(0, out.indices()[0], out.values())
    dinv = deg.clamp_min(1e-12).pow(-1.0)
    return torch.sparse_coo_tensor(out.indices(), out.values() * dinv[out.indices()[0]],
                                   (n, n)).coalesce()


def sample_edges(adj, k, seed=0):
    """At most k random in-neighbours per row, as (row, col).  Deterministic."""
    adj = adj.coalesce()
    row, col = adj.indices()
    n = adj.shape[0]
    g = torch.Generator(device=row.device).manual_seed(seed)
    order = torch.argsort(row.to(torch.float64) + torch.rand(row.numel(), generator=g,
                                                             dtype=torch.float64, device=row.device))
    row_s = row[order]
    counts = torch.bincount(row_s, minlength=n)
    start = torch.cumsum(counts, 0) - counts
    rank = torch.arange(row.numel(), device=row.device) - start[row_s]
    keep = order[rank < k]
    return row[keep], col[keep]


class SparseGAT(nn.Module):
    """Single-head GAT over a sampled neighbourhood."""

    def __init__(self, in_dim, out_dim, k=25, dropout=0.5):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(out_dim))
        self.a_dst = nn.Parameter(torch.zeros(out_dim))
        self.k = k
        self.dropout = dropout
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, adj, edges=None):
        n = x.shape[0]
        h = self.lin(F.dropout(x, self.dropout, training=self.training))
        row, col = sample_edges(adj, self.k) if edges is None else edges
        e = F.leaky_relu((h[col] * self.a_src).sum(-1) + (h[row] * self.a_dst).sum(-1), 0.2)
        e = e - e.max()
        ex = e.exp()
        den = torch.zeros(n, device=x.device).index_add_(0, row, ex)
        alpha = ex / (den[row] + 1e-16)
        out = torch.zeros(n, h.shape[1], device=x.device).index_add_(
            0, row, alpha.unsqueeze(-1) * h[col])
        return F.elu(out), (row, col, alpha)


# --------------------------------------------------------------------------
# 1. HAN (WWW'19)
# --------------------------------------------------------------------------
class HANEncoder(nn.Module):
    needs_pretrain = False

    def __init__(self, in_dim, hid, n_layers, dropout=0.5):
        super().__init__()
        self.n_layers = n_layers
        self.gcn = nn.ModuleList([GCNLayer(in_dim, hid, dropout) for _ in range(n_layers)])
        self.att = SemanticAttention(hid, n_layers)

    def _norms(self, adjs):
        key = ("han_norm", tuple(a.values().data_ptr() for a in adjs))
        hit = adjs.cache.get("_key") == key
        if not hit:
            adjs.cache["_key"] = key
            adjs.cache["han_norm"] = [sym_norm(a) for a in adjs]
        return adjs.cache["han_norm"]

    def encode(self, x, adjs):
        norms = self._norms(adjs)
        hs = [self.gcn[i](x, norms[i]) for i in range(self.n_layers)]
        return self.att(hs)


# --------------------------------------------------------------------------
# 2. SeHGNN (AAAI'23)
# --------------------------------------------------------------------------
class SeTransformer(nn.Module):
    """The transformer-based semantic fusion of SeHGNN, ported verbatim."""

    def __init__(self, n_channels, num_heads=1, att_drop=0.0):
        super().__init__()
        self.q = nn.Linear(n_channels, n_channels // 4)
        self.k = nn.Linear(n_channels, n_channels // 4)
        self.v = nn.Linear(n_channels, n_channels)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.att_drop = nn.Dropout(att_drop)

    def forward(self, x):
        B, M, C = x.shape
        f = self.q(x).unsqueeze(1)          # [B, 1, M, C/4]
        g = self.k(x).unsqueeze(1).transpose(-1, -2)
        h = self.v(x).unsqueeze(1)
        beta = F.softmax(f @ g / math.sqrt(f.size(-1)), dim=-1)
        beta = self.att_drop(beta)
        return (self.gamma * (beta @ h)).squeeze(1) + x


class SeHGNNEncoder(nn.Module):
    needs_pretrain = False

    def __init__(self, in_dim, hid, n_layers, dropout=0.5, hops=2, att_drop=0.0):
        super().__init__()
        self.n_layers = n_layers
        self.hops = hops
        self.proj = nn.ModuleList([nn.Linear(in_dim * (hops + 1), hid) for _ in range(n_layers)])
        self.norm = nn.LayerNorm([n_layers, hid])
        self.act = nn.PReLU()
        self.dropout = dropout
        self.fusion = SeTransformer(hid, att_drop=att_drop)
        self.fc = nn.Linear(n_layers * hid, hid)

    def _feats(self, x, adjs):
        key = ("sehgnn", x.data_ptr(), tuple(a.values().data_ptr() for a in adjs))
        if adjs.cache.get("_key_s") != key:
            feats = []
            for a in adjs:
                r = row_norm(a)
                xs, h = [x], x
                for _ in range(self.hops):
                    h = torch.sparse.mm(r, h)
                    xs.append(h)
                feats.append(torch.cat(xs, dim=-1))
            adjs.cache["_key_s"] = key
            adjs.cache["feats"] = feats
        return adjs.cache["feats"]

    def encode(self, x, adjs):
        feats = self._feats(x, adjs)
        z = torch.stack([self.proj[i](feats[i]) for i in range(self.n_layers)], dim=1)
        z = self.norm(z)
        z = self.act(z)
        z = F.dropout(z, self.dropout, training=self.training)
        z = self.fusion(z)
        return self.fc(z.reshape(x.shape[0], -1))


# --------------------------------------------------------------------------
# 3. GRAF (Sci Rep'24)
# --------------------------------------------------------------------------
class GRAFEncoder(nn.Module):
    """Neighbour attention + association attention -> one fused weighted graph."""

    needs_pretrain = False

    def __init__(self, in_dim, hid, n_layers, dropout=0.5, k=25, warmup=30):
        super().__init__()
        self.n_layers = n_layers
        self.k = k
        self.warmup = warmup
        self.gat = nn.ModuleList([SparseGAT(in_dim, hid, k, dropout) for _ in range(n_layers)])
        self.att = SemanticAttention(hid, n_layers)
        self.gc1 = GCNLayer(in_dim, hid, dropout)
        self.gc2 = GCNLayer(hid, hid, dropout)
        self.register_buffer("fused_idx", None)
        self.register_buffer("fused_val", None)
        # kept outside the state dict: (re)built by prepare / refresh_fused
        self.parts = None
        self.beta = None
        self.n_nodes = None
        self._beta_override = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """The fused graph is itself a buffer; copy it by reference.

        A freshly built encoder has these buffers set to None, so the default
        loader would try to `copy_` a 4M-entry index into None and fail.  The
        keys are removed from the dict, handed over directly, and the
        resulting missing-key report is filtered.
        """
        moved = {}
        for k in ("fused_idx", "fused_val"):
            key = prefix + k
            if key in state_dict:
                moved[k] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        for k, v in moved.items():
            setattr(self, k, v)
            if prefix + k in missing_keys:
                missing_keys.remove(prefix + k)

    # -- stage 1: learn the attentions, fuse the layers --------------------
    def prepare(self, model, data, cfg, adjs):
        x, y = data.x, data.y
        tr = torch.from_numpy(np.asarray(data.train_idx, dtype=np.int64))
        params = (list(self.gat.parameters()) + list(self.att.parameters())
                  + list(model.head.parameters()))
        opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["wd"])
        edges = [sample_edges(a, self.k) for a in adjs]
        for _ in range(self.warmup):
            self.train()
            opt.zero_grad()
            hs = [self.gat[i](x, adjs[i], edges[i])[0] for i in range(self.n_layers)]
            loss = F.cross_entropy(model.head(self.att(hs))[tr], y[tr].to(x.device))
            loss.backward()
            opt.step()
        self.eval()
        with torch.no_grad():
            hs, infos = [], []
            for i in range(self.n_layers):
                h, info = self.gat[i](x, adjs[i], edges[i])
                hs.append(h)
                infos.append(info)
            w = [self.att.A[i](hs[i]) for i in range(self.n_layers)]
            beta = F.softmax(torch.cat(w, -1), dim=-1).mean(0)      # [L]

            parts = []
            n = x.shape[0]
            for i, (row, col, alpha) in enumerate(infos):
                a = adjs[i].coalesce()
                r, c = a.indices()
                base = alpha.mean().clamp_min(1e-4)
                # beta is kept out of the per-layer parts so that it stays a free
                # relation-level variable: fused(beta) = sum_l beta_l * parts_l
                weights = torch.full((a._nnz(),), float(base), device=x.device)
                # coalesce() sorts by (row, col), so r * n + c is sorted and a
                # searchsorted keyed on the same value finds each sampled edge
                keys = r * n + c
                q = row * n + col
                pos = torch.searchsorted(keys, q).clamp(max=a._nnz() - 1)
                ok = keys[pos] == q
                weights[pos[ok]] = alpha[ok]
                parts.append(torch.sparse_coo_tensor(
                    torch.stack([r, c]), weights, a.shape).coalesce())

            self._bake(parts, beta, n)

    # -- the fusion weights as a free relation-level variable --------------
    def _bake(self, parts, beta, n):
        """Keep the per-layer parts and the fusion weights separately.

        Bakes the same fused adjacency as before so the checkpoint stays
        compatible, but also retains `parts`, which lets `fuse(beta)` rebuild
        the fusion under a different beta -- that is the relation-level handle
        a backbone with no per-relation parameters would otherwise lack.
        """
        self.parts = [p.coalesce() for p in parts]
        self.beta = beta.detach().clone()
        self.n_nodes = int(n)
        self._beta_override = None
        fused = self.parts[0] * self.beta[0]
        for i in range(1, len(self.parts)):
            fused = fused + self.parts[i] * self.beta[i]
        fused = fused.coalesce()
        self.fused_idx = fused.indices()
        self.fused_val = fused.values()

    def set_beta(self, beta):
        """Override the fusion weights; None restores the baked ones."""
        self._beta_override = None if beta is None else beta.clone()

    def fuse(self, beta=None):
        b = self._beta_override if beta is None else beta
        if self.parts is None or b is None:
            return torch.sparse_coo_tensor(
                self.fused_idx, self.fused_val, (self.n_nodes, self.n_nodes)).coalesce()
        out = self.parts[0] * b[0]
        for i in range(1, len(self.parts)):
            out = out + self.parts[i] * b[i]
        # weights can go negative under a gate step; keep the magnitude so the
        # symmetric normalisation stays well defined
        return torch.sparse_coo_tensor(out.indices(), out.values().abs(),
                                       out.shape).coalesce()

    def norm_fused(self, x, adjs=None):
        """The fused, symmetrically normalised adjacency.

        Falls back to an unweighted layer average if `prepare` has not run,
        which only happens when the encoder is used outside `fit`.
        """
        if self.fused_idx is None:
            a = sym_norm(adjs[0])
            for adj in adjs[1:]:
                a = a + sym_norm(adj)
            return torch.sparse_coo_tensor(a.indices(), a.values() / self.n_layers,
                                           a.shape).coalesce()
        return sym_norm(self.fuse())

    def encode(self, x, adjs):
        a = self.norm_fused(x, adjs)
        return self.gc2(self.gc1(x, a), a)


BACKBONES = {
    "han": HANEncoder,
    "sehgnn": SeHGNNEncoder,
    "graf": GRAFEncoder,
}
