"""Multiplex graph data containers and loading."""
import copy
import json
import os

import numpy as np
import scipy.sparse as sp
import torch


def _sparse_from_npz(npz, prefix=""):
    shape = tuple(npz[f"{prefix}shape"])
    return sp.csr_matrix((npz[f"{prefix}data"], npz[f"{prefix}indices"], npz[f"{prefix}indptr"]), shape=shape)


def normalize_adj(adj, add_self=True, self_scale=1.0):
    """Symmetric normalisation D^{-1/2}(A+sI)D^{-1/2} (as in DMGI / HDMI)."""
    adj = sp.csr_matrix(adj, dtype=np.float32)
    if add_self:
        adj = adj + sp.eye(adj.shape[0], dtype=np.float32) * self_scale
    deg = np.asarray(adj.sum(1)).ravel()
    d_inv_sqrt = np.power(deg, -0.5, dtype=np.float32)
    d_inv_sqrt[~np.isfinite(d_inv_sqrt)] = 0.0
    d = sp.diags(d_inv_sqrt)
    return (d @ adj @ d).tocsr().astype(np.float32)


def to_torch_sparse(adj):
    adj = adj.tocoo()
    idx = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64))
    val = torch.from_numpy(adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, adj.shape).coalesce()


class MultiplexData:
    """One multiplex graph: shared node set, several relation layers."""

    def __init__(self, root, name):
        self.root = root
        self.name = name
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"dataset '{name}' not found under {root!r}; expected "
                f"meta.json, data.npz and layer_*.npz in that directory.")
        with open(os.path.join(d, "meta.json")) as f:
            self.meta = json.load(f)

        npz = np.load(os.path.join(d, "data.npz"))
        self.x_sp = _sparse_from_npz(npz, "x_")
        self.x = torch.from_numpy(self.x_sp.toarray().astype(np.float32))
        self.y = torch.from_numpy(npz["y"].astype(np.int64))
        self.train_idx = npz["train_idx"].astype(np.int64)
        self.val_idx = npz["val_idx"].astype(np.int64)
        self.test_idx = npz["test_idx"].astype(np.int64)

        self.layer_names = sorted([f[6:-4] for f in os.listdir(d) if f.startswith("layer_")])
        self.raw_adjs = {}
        for ln in self.layer_names:
            z = np.load(os.path.join(d, f"layer_{ln}.npz"))
            shape = tuple(z["shape"])
            self.raw_adjs[ln] = sp.csr_matrix((z["data"], (z["row"], z["col"])), shape=shape)

        self.num_nodes = self.x.shape[0]
        self.num_features = self.x.shape[1]
        self.num_classes = int(self.meta["num_classes"])

    def adjs(self, add_self=True, self_scale=1.0):
        return {ln: to_torch_sparse(normalize_adj(a, add_self, self_scale)) for ln, a in self.raw_adjs.items()}

    def edge_index(self, layer):
        a = self.raw_adjs[layer].tocoo()
        return torch.from_numpy(np.vstack([a.row, a.col]).astype(np.int64))

    def masks(self, train_idx=None):
        tr = self.train_idx if train_idx is None else np.asarray(train_idx)
        out = {}
        for name, idx in (("train", tr), ("val", self.val_idx), ("test", self.test_idx)):
            m = torch.zeros(self.num_nodes, dtype=torch.bool)
            m[torch.from_numpy(np.asarray(idx))] = True
            out[name] = m
        return out

    def without_edges(self, nodes, layers=None):
        """Graph with every edge incident to `nodes` removed in the given layers.

        `layers=None` removes them in *all* layers, which is the standard node
        unlearning request: a deleted node neither sends nor receives messages,
        so it has no influence on the model.  Passing a subset keeps the node
        connected in the remaining layers -- the request type that only exists
        on a multiplex graph (layer-wise deletion).  The original graph stays
        reachable as `.orig` for inference-time evaluation.
        """
        nodes = np.asarray(nodes, dtype=np.int64)
        sel = self.layer_names if layers is None else [l for l in layers
                                                       if l in self.raw_adjs]
        new = copy.copy(self)
        new.raw_adjs = {}
        for ln, a in self.raw_adjs.items():
            if ln in sel:
                b = a.tolil(copy=True)
                b[nodes, :] = 0
                b[:, nodes] = 0
                new.raw_adjs[ln] = b.tocsr().astype(np.float32)
            else:
                new.raw_adjs[ln] = a
        new.orig = self
        return new

    def subset_graph(self, nodes):
        """Induced subgraph on `nodes` (relabelled 0..k-1), for sharded methods."""
        nodes = np.asarray(nodes)
        remap = -np.ones(self.num_nodes, dtype=np.int64)
        remap[nodes] = np.arange(len(nodes))
        sub = MultiplexData.__new__(MultiplexData)
        sub.name = self.name
        sub.meta = self.meta
        sub.num_nodes = len(nodes)
        sub.num_features = self.num_features
        sub.num_classes = self.num_classes
        sub.x_sp = self.x_sp[nodes]
        sub.x = self.x[nodes]
        sub.y = self.y[nodes]
        sub.layer_names = self.layer_names
        sub.raw_adjs = {}
        for ln, a in self.raw_adjs.items():
            b = a.tocsr()[nodes][:, nodes].tocoo()
            sub.raw_adjs[ln] = sp.csr_matrix((b.data, (b.row, b.col)), shape=(len(nodes), len(nodes)))
        sub.global_nodes = nodes
        for split in ("train_idx", "val_idx", "test_idx"):
            sub.__dict__[split] = remap[getattr(self, split)]
            sub.__dict__[split] = sub.__dict__[split][sub.__dict__[split] >= 0].astype(np.int64)
        return sub


def load(root, name):
    return MultiplexData(root, name)
