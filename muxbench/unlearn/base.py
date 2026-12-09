"""Shared helpers for unlearning methods."""
import copy

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from ..train import build_model, pretrain, train_supervised, get_adjs


def select_forget(data, ratio=0.2, seed=0, target_class=False):
    """A class-stratified unlearning request of `ratio` x |train| nodes.

    Each class contributes its own `ratio` share, so the request keeps the
    class mix of the training set.  `target_class=True` draws half of the
    request from one random class instead.
    """
    rng = np.random.RandomState(seed)
    train = np.asarray(data.train_idx)
    y = data.y.detach().cpu().numpy()
    if target_class:
        n_f = max(2, int(round(len(train) * ratio)))
        n_cls = n_f // 2
        forget = set(rng.choice(train, n_f - n_cls, replace=False).tolist())
        cls = int(rng.randint(data.num_classes))
        cand = train[y[train] == cls]
        if len(cand) > 0:
            forget |= set(rng.choice(cand, min(n_cls, len(cand)),
                                     replace=False).tolist())
        return np.array(sorted(forget), dtype=np.int64)

    parts = []
    for c in np.unique(y[train]):
        idx = train[y[train] == c]
        n_c = int(round(len(idx) * ratio))
        if n_c > 0:
            parts.append(rng.choice(idx, min(n_c, len(idx)), replace=False))
    return np.sort(np.concatenate(parts)).astype(np.int64)


def eval_graph(data):
    """Graph used at inference: the unlearned graph G\\u itself.

    Deleting a node deletes its edges, so the deleted nodes are isolated at
    both training and evaluation time -- no structural leakage from the
    removed edges can inflate the forget accuracy.
    """
    return data


def eval_logits(model, data, backbone):
    g = eval_graph(data)
    model.eval()
    with torch.no_grad():
        logits, emb = model(g.x, get_adjs(g, backbone))
    return logits, emb


def k_hop_nodes(data, nodes, k=2):
    """Union over all layers of the k-hop neighbourhood of `nodes`."""
    nodes = np.asarray(nodes)
    cur = np.zeros(data.num_nodes, dtype=bool)
    cur[nodes] = True
    for _ in range(k):
        nxt = cur.copy()
        for a in data.raw_adjs.values():
            nxt |= np.asarray(a[cur].sum(0)).ravel() > 0
        cur = nxt
    return np.where(cur)[0]


def remove_edges_incident(data, nodes):
    """Drop every edge touching `nodes` in every layer (GIF's unlearned graph)."""
    nodes = np.asarray(nodes)
    drop = np.zeros(data.num_nodes, dtype=bool)
    drop[nodes] = True
    out = {}
    for ln, a in data.raw_adjs.items():
        a = a.tocoo()
        keep = ~(drop[a.row] | drop[a.col])
        out[ln] = sp.csr_matrix((a.data[keep], (a.row[keep], a.col[keep])), shape=a.shape)
    return out


def adjs_from_raw(raw, backbone):
    from ..data import normalize_adj, to_torch_sparse
    from ..train import RAW_ADJ, LayerList
    if backbone in RAW_ADJ:      # HAN / SeHGNN / GRAF normalise themselves
        return LayerList([to_torch_sparse(a.astype(np.float32)) for a in raw.values()])
    sc = 3.0 if backbone in ("dmgi", "hdmi") else 1.0
    return LayerList([to_torch_sparse(normalize_adj(a, True, sc)) for a in raw.values()])


def train_from_scratch(data, cfg, train_idx=None, seed=0, epochs=None, raw_override=None):
    """Build + pretrain + supervised-train one model (used by retrain/sharding)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg["backbone"], data, hid=cfg["hid"], dropout=cfg["dropout"])
    if getattr(model.encoder, "needs_pretrain", False):
        pretrain(model, data, cfg, epochs=cfg.get("shard_pretrain_epochs"))
    adjs = (adjs_from_raw(raw_override, cfg["backbone"]) if raw_override is not None
            else get_adjs(data, cfg["backbone"]))
    if hasattr(model.encoder, "prepare"):     # GRAF fuses before it classifies
        # the fusion warm-up also sees only the allowed supervised nodes
        prepare_data = copy.copy(data)
        prepare_data.train_idx = (data.train_idx if train_idx is None
                                  else np.asarray(train_idx, dtype=np.int64))
        model.encoder.prepare(model, prepare_data, cfg, adjs)
    train_supervised(model, data, cfg, train_idx=train_idx, adjs=adjs,
                     max_epochs=epochs)
    model.eval()
    return model


def clone_model(model):
    return copy.deepcopy(model)


class Ensemble(nn.Module):
    """Weighted ensemble over shard models; each shard scores every node."""

    def __init__(self, models, weights=None):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        w = torch.ones(len(models)) / len(models) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        self.weights = torch.nn.Parameter(w, requires_grad=False)

    def forward(self, x, adjs_list):
        logits = 0.0
        for i, (m, adjs) in enumerate(zip(self.models, adjs_list)):
            logits = logits + self.weights[i] * m(x, adjs)[0]
        return logits, None

    def predict_list(self, x, adjs_list):
        return [m(x, adjs)[0] for m, adjs in zip(self.models, adjs_list)]
