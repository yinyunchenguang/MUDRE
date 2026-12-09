"""Model wrapper, training loops and evaluation helpers."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import macro_f1
from .models import BACKBONES as _SELFSUP
from .models_sup import BACKBONES as _SUPERVISED

BACKBONES = {**_SELFSUP, **_SUPERVISED}
RAW_ADJ = {"han", "sehgnn", "graf"}
# dropout used by each architecture; everything else
# (hid, lr, wd, epochs, patience) stays shared across backbones
BACKBONE_DROPOUT = {"han": 0.5, "sehgnn": 0.7, "graf": 0.3}


class LayerList(list):
    """Adjacency list that also carries a per-call cache.

    SeHGNN and HAN precompute propagation on first use; keying the cache on the
    list object means a new graph (G\\u, a shard) never reads a stale entry.
    """

    def __init__(self, items):
        super().__init__(items)
        self.cache = {}


class MuxModel(nn.Module):
    """Backbone encoder + linear classification head."""

    def __init__(self, encoder, hid, n_classes):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hid, n_classes)

    def forward(self, x, adjs):
        emb = self.encoder.encode(x, adjs)
        return self.head(emb), emb

    def head_from_emb(self, emb):
        return self.head(emb)


def build_model(backbone, data, hid=64, dropout=0.5, device=None):
    device = data.x.device if device is None else device
    n_layers = len(data.layer_names)
    if backbone == "dmgi":
        enc = BACKBONES[backbone](data.num_features, hid, n_layers, dropout=dropout,
                                  reg_coef=1e-3, n_nodes=data.num_nodes)
    elif backbone == "hdmi":
        enc = BACKBONES[backbone](data.num_features, hid, n_layers)
    elif backbone == "mhgcn":
        enc = BACKBONES[backbone](data.num_features, hid, n_layers, dropout=dropout)
    elif backbone == "gcnmux":
        enc = BACKBONES[backbone](data.num_features, hid, n_layers, dropout=dropout)
    elif backbone in _SUPERVISED:
        enc = BACKBONES[backbone](data.num_features, hid, n_layers,
                                  dropout=BACKBONE_DROPOUT.get(backbone, dropout))
    else:
        raise ValueError(backbone)
    return MuxModel(enc, hid, data.num_classes).to(device)


def self_scale(backbone):
    """DMGI / HDMI add 3I before normalisation (args.sc=3.0 in both repos)."""
    return 3.0 if backbone in ("dmgi", "hdmi") else 1.0


def get_adjs(data, backbone):
    """Adjacencies in the form the backbone expects.

    The supervised trio normalises internally (each of them uses a different
    rule: symmetric for HAN/GRAF, row-mean for SeHGNN), so they get the raw
    layers with self-loops added by their own encoders.
    """
    if backbone in RAW_ADJ:
        from .data import to_torch_sparse
        items = [to_torch_sparse(data.raw_adjs[ln].astype(np.float32))
                 for ln in data.layer_names]
    else:
        items = list(data.adjs(add_self=True, self_scale=self_scale(backbone)).values())
    return LayerList([a.to(data.x.device) for a in items])


@torch.no_grad()
def logits_on(model, x, adjs):
    model.eval()
    return model(x, adjs)[0]


def accuracy(logits, y, idx):
    if len(idx) == 0:
        return float("nan")
    pred = logits[idx].argmax(-1)
    return float((pred == y[idx].to(pred.device)).float().mean())


def class_weights(data, idx, cfg=None):
    """Inverse-frequency class weights, mean 1; None for balanced data.

    With `class_weight="auto"` (the default), weights are applied only when
    the rarest class is at least four times rarer than the commonest.
    """
    mode = str((cfg or {}).get("class_weight", "auto")).lower()
    if mode in ("none", "false", "0", "off"):
        return None
    y = data.y.detach().cpu().numpy()
    cnt = np.bincount(y[np.asarray(idx, dtype=np.int64)],
                      minlength=data.num_classes).astype(np.float64)
    if mode == "auto" and cnt.max() / max(cnt.min(), 1.0) < 4.0:
        return None
    return torch.tensor(cnt.sum() / (len(cnt) * np.maximum(cnt, 1.0)),
                        dtype=torch.float32, device=data.x.device)


def _sel(idx):
    """Index tensor from an index array or a boolean mask."""
    if isinstance(idx, torch.Tensor) and idx.dtype == torch.bool:
        return torch.nonzero(idx, as_tuple=False).squeeze(1)
    if isinstance(idx, np.ndarray) and idx.dtype == bool:
        return torch.from_numpy(np.nonzero(idx)[0])
    return torch.as_tensor(np.asarray(idx, dtype=np.int64))


def ce_loss(logits, data, idx, cfg=None, weight=None, reduction="mean"):
    """Class-weighted cross-entropy on the node subset `idx`."""
    sel = _sel(idx)
    if weight is None:
        weight = class_weights(data, sel.numpy(), cfg)
    return F.cross_entropy(logits[sel], data.y[sel].to(logits.device), weight=weight,
                           reduction=reduction)


def train_supervised(model, data, cfg, train_idx=None, adjs=None, x=None,
                     max_epochs=None, verbose=False):
    """Cross-entropy training with early stopping on validation macro-F1."""
    x = data.x if x is None else x
    adjs = get_adjs(data, cfg["backbone"]) if adjs is None else adjs
    tr = data.train_idx if train_idx is None else np.asarray(train_idx)
    tr = torch.from_numpy(np.asarray(tr, dtype=np.int64))
    va = torch.from_numpy(np.asarray(data.val_idx, dtype=np.int64))
    if len(va) == 0:          # shard subgraphs carry no validation split
        va = tr

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    epochs = cfg["epochs"] if max_epochs is None else max_epochs
    weight = class_weights(data, tr.numpy(), cfg)
    best_state, best_val, wait = None, -1.0, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits, _ = model(x, adjs)
        loss = F.cross_entropy(logits[tr], data.y[tr].to(logits.device), weight=weight)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits, _ = model(x, adjs)
            # On an imbalanced split accuracy is maximised by the constant
            # predictor, so it cannot be the criterion that decides when the
            # model has learned -- there macro-F1 is used instead.  Balanced
            # datasets keep accuracy, which is what every earlier checkpoint
            # in the benchmark was selected on.
            val = (macro_f1(logits, data.y, va) if weight is not None
                   else accuracy(logits, data.y, va))
        if val > best_val:
            best_val, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
        if verbose and ep % 20 == 0:
            print(f"    ep {ep:3d} loss {loss.item():.4f} val {val:.4f}")
    model.epochs_run = ep + 1 if epochs else 0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def pretrain(model, data, cfg, epochs=None):
    """Self-supervised pretraining for DMGI / HDMI (original objectives)."""
    if not getattr(model.encoder, "needs_pretrain", False):
        return model
    x = data.x
    adjs = get_adjs(data, cfg["backbone"])
    opt = torch.optim.Adam(model.encoder.parameters(), lr=cfg["pretrain_lr"])
    epochs = cfg["pretrain_epochs"] if epochs is None else epochs
    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = model.encoder.selfsup_loss(x, adjs)
        loss.backward()
        opt.step()
        if loss.item() < best:
            best, best_state, wait = loss.item(), copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["pretrain_patience"]:
                break
    model.pretrain_epochs_run = ep + 1 if epochs else 0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def fit(backbone, data, cfg, seed=0, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(backbone, data, hid=cfg["hid"], dropout=cfg["dropout"])
    adjs = get_adjs(data, backbone)
    if hasattr(model.encoder, "prepare"):
        # GRAF learns its attentions in a warm-up, then freezes the fused graph
        model.encoder.prepare(model, data, cfg, adjs)
    if getattr(model.encoder, "needs_pretrain", False):
        pretrain(model, data, cfg)
    train_supervised(model, data, cfg, adjs=adjs, verbose=verbose)
    model.eval()
    return model
