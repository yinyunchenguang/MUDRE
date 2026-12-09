"""Four multiplex-graph backbones.

Each encoder maps (node features, list of per-layer adjacencies) to node
embeddings.  DMGI and HDMI additionally expose their self-supervised
pretraining objective, exactly as in their original repositories.

Sources (vendored, minimal changes):
  DMGI  : pcy1302/DMGI  -- layers/gcn.py, layers/discriminator.py,
          layers/attention.py, models/DMGI.py
  HDMI  : baoyujing/HDMI -- layers/gcn.py, layers/discriminator.py,
          models/hdmi.py
  MHGCN : NSSSJSS/MHGCN  -- src/Model.py, src/Decoupling_matrix_aggregation.py
  GCN   : Kipf & Welling GCN adapted to multiplex graphs by averaging the
          symmetrically normalised layer adjacencies (no official multiplex
          GCN release exists; this is the standard GCN-avg baseline).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# shared layers
# --------------------------------------------------------------------------
class GCNLayer(nn.Module):
    """DMGI/HDMI style layer: dropout -> linear -> A @ X -> activation."""

    def __init__(self, in_ft, out_ft, dropout=0.0, act=True, bias=False):
        super().__init__()
        self.lin = nn.Linear(in_ft, out_ft, bias=bias)
        self.dropout = dropout
        self.act = nn.ReLU() if act else nn.Identity()
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.lin(x)
        x = torch.spmm(adj, x)
        return self.act(x)


class Discriminator(nn.Module):
    """DMGI bilinear discriminator."""

    def __init__(self, n_h):
        super().__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)
        nn.init.xavier_uniform_(self.f_k.weight)

    def forward(self, c, h_pl, h_mi):
        c_x = c.unsqueeze(0).expand_as(h_pl)
        sc_1 = self.f_k(h_pl, c_x).squeeze(-1)
        sc_2 = self.f_k(h_mi, c_x).squeeze(-1)
        return torch.cat((sc_1, sc_2), 0)


class InterDiscriminator(nn.Module):
    """HDMI high-order (extrinsic / intrinsic / joint) discriminator."""

    def __init__(self, n_h, ft_size):
        super().__init__()
        self.f_k_bilinear_e = nn.Bilinear(n_h, n_h, 1)
        self.f_k_bilinear_i = nn.Bilinear(ft_size, n_h, 1)
        self.f_k_bilinear_j = nn.Bilinear(n_h, n_h, 1)
        self.linear_c = nn.Linear(n_h, n_h)
        self.linear_f = nn.Linear(ft_size, n_h)
        self.linear_cf = nn.Linear(n_h * 2, n_h)
        self.act = nn.Sigmoid()
        for m in self.modules():
            if isinstance(m, (nn.Bilinear, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, f_pl, f_mi):
        c_x = c.unsqueeze(0).expand_as(h_pl)
        c_x_0 = self.act(c_x)

        logits_1 = self.f_k_bilinear_e(c_x_0, h_pl).squeeze(-1)
        logits_2 = self.f_k_bilinear_e(c_x_0, h_mi).squeeze(-1)
        logits_nodes = torch.stack([logits_1, logits_2], 0)

        logits_1 = self.f_k_bilinear_i(f_pl, h_pl).squeeze(-1)
        logits_2 = self.f_k_bilinear_i(f_pl, h_mi).squeeze(-1)
        logits_locs = torch.stack([logits_1, logits_2], 0)

        c_x = self.act(self.linear_c(self.act(c_x)))
        f_pl = self.act(self.linear_f(f_pl))
        f_mi = self.act(self.linear_f(f_mi))

        cs_pl = self.act(self.linear_cf(torch.cat([c_x, f_pl], dim=-1)))
        cs_mi = self.act(self.linear_cf(torch.cat([c_x, f_mi], dim=-1)))

        logits_1 = self.f_k_bilinear_j(cs_pl, h_pl).squeeze(-1)
        logits_2 = self.f_k_bilinear_j(cs_mi, h_pl).squeeze(-1)
        logits_cs = torch.stack([logits_1, logits_2], 0)
        return logits_nodes, logits_locs, logits_cs


class SemanticAttention(nn.Module):
    """DMGI semantic attention over layers (nheads=1 by default)."""

    def __init__(self, n_h, n_layers):
        super().__init__()
        self.n_layers = n_layers
        self.A = nn.ModuleList([nn.Linear(n_h, 1) for _ in range(n_layers)])
        for a in self.A:
            nn.init.xavier_normal_(a.weight)
            a.bias.data.fill_(0.0)

    def forward(self, h_list):
        attn = [self.A[i](h_list[i]) for i in range(self.n_layers)]  # n x 1 each
        attn = F.softmax(torch.cat(attn, -1), dim=-1)                # n x L
        h = torch.stack(h_list, 0)                                   # L x n x d
        return (h * attn.t().unsqueeze(-1)).sum(0)


# --------------------------------------------------------------------------
# 1. DMGI (AAAI'20)
# --------------------------------------------------------------------------
class DMGIEncoder(nn.Module):
    needs_pretrain = True

    def __init__(self, in_dim, hid, n_layers, dropout=0.5, reg_coef=1e-3, n_nodes=None):
        super().__init__()
        self.n_layers = n_layers
        self.reg_coef = reg_coef
        self.gcn = nn.ModuleList([GCNLayer(in_dim, hid, dropout) for _ in range(n_layers)])
        self.disc = Discriminator(hid)
        self.attn = SemanticAttention(hid, n_layers)
        self.H = nn.Parameter(torch.empty(1, n_nodes, hid))
        nn.init.xavier_normal_(self.H)

    def encode(self, x, adjs):
        hs = [self.gcn[i](x, adjs[i]) for i in range(self.n_layers)]
        return self.attn(hs)

    def encode_all(self, x, adjs):
        hs = [self.gcn[i](x, adjs[i]) for i in range(self.n_layers)]
        return self.attn(hs), hs

    def selfsup_loss(self, x, adjs):
        idx = torch.randperm(x.shape[0], device=x.device)
        h1, h1_all = self.encode_all(x, adjs)
        h2, h2_all = self.encode_all(x[idx], adjs)
        b_xent = torch.nn.BCEWithLogitsLoss()
        n = x.shape[0]
        lbl = torch.cat([torch.ones(n, device=x.device), torch.zeros(n, device=x.device)])
        loss = 0.0
        for i in range(self.n_layers):
            c = torch.sigmoid(h1_all[i].mean(0))
            loss = loss + b_xent(self.disc(c, h1_all[i], h2_all[i]), lbl)
        reg = ((self.H - h1.unsqueeze(0)) ** 2).sum() - ((self.H - h2.unsqueeze(0)) ** 2).sum()
        return loss + self.reg_coef * reg


# --------------------------------------------------------------------------
# 2. HDMI (WWW'21)
# --------------------------------------------------------------------------
class HDMIEncoder(nn.Module):
    needs_pretrain = True

    def __init__(self, in_dim, hid, n_layers, coef_layers=(1, 2, 0.001), coef_fusion=(0.01, 0.1, 0.001)):
        super().__init__()
        self.n_layers = n_layers
        self.coef_l = coef_layers
        self.coef_f = coef_fusion
        self.gcn_list = nn.ModuleList([GCNLayer(in_dim, hid) for _ in range(n_layers)])
        self.w_list = nn.ModuleList([nn.Linear(hid, hid, bias=False) for _ in range(n_layers)])
        self.y_list = nn.ModuleList([nn.Linear(hid, 1) for _ in range(n_layers)])
        self.disc_layers = InterDiscriminator(hid, in_dim)
        self.disc_fusion = InterDiscriminator(hid, in_dim)
        self.att_act1 = nn.Tanh()
        self.att_act2 = nn.Softmax(dim=-1)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Bilinear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def combine_att(self, h_list):
        scores = []
        for i, h in enumerate(h_list):
            scores.append(self.y_list[i](torch.tanh(self.w_list[i](h))))
        score = self.att_act2(self.att_act1(torch.cat(scores, -1))).unsqueeze(-1)
        h = torch.stack(h_list, 1)
        return torch.sum(score * h, dim=1)

    def encode(self, x, adjs):
        h_list = [self.gcn_list[i](x, adjs[i]) for i in range(self.n_layers)]
        return self.combine_att(h_list)

    def _loss(self, logits):
        n = logits.shape[1]
        lbl = torch.stack([torch.ones(n, device=logits.device), torch.zeros(n, device=logits.device)], 0)
        return F.binary_cross_entropy_with_logits(logits, lbl)

    def selfsup_loss(self, x, adjs):
        idx = torch.randperm(x.shape[0], device=x.device)
        x_neg = x[idx]
        le, li, lj = 0.0, 0.0, 0.0
        h_list, h_neg = [], []
        for i in range(self.n_layers):
            h1 = self.gcn_list[i](x, adjs[i])
            h2 = self.gcn_list[i](x_neg, adjs[i])
            h_list.append(h1)
            h_neg.append(h2)
            c = h1.mean(0)
            e, i_, j = self.disc_layers(c, h1, h2, x, x_neg)
            le, li, lj = le + self._loss(e), li + self._loss(i_), lj + self._loss(j)
        h1f = self.combine_att(h_list)
        h2f = self.combine_att(h_neg)
        c = h1f.mean(0)
        e, i_, j = self.disc_fusion(c, h1f, h2f, x, x_neg)
        loss = (self.coef_l[0] * le + self.coef_l[1] * li + self.coef_l[2] * lj
                + self.coef_f[0] * self._loss(e) + self.coef_f[1] * self._loss(i_)
                + self.coef_f[2] * self._loss(j))
        return loss


# --------------------------------------------------------------------------
# 3. MHGCN (KDD'22)
# --------------------------------------------------------------------------
class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        stdv = 1.0 / math.sqrt(out_features)
        nn.init.uniform_(self.weight, -stdv, stdv)
        nn.init.uniform_(self.bias, -stdv, stdv)

    def forward(self, x, adj):
        return torch.spmm(adj, x @ self.weight) + self.bias


class MHGCNEncoder(nn.Module):
    """Learnable layer weights + two-layer GCN, (U1+U2)/2 pooling."""

    needs_pretrain = False

    def __init__(self, in_dim, hid, n_layers, dropout=0.5):
        super().__init__()
        self.n_layers = n_layers
        self.gc1 = GraphConvolution(in_dim, hid)
        self.gc2 = GraphConvolution(hid, hid)
        self.dropout = dropout
        self.weight_b = nn.Parameter(torch.empty(n_layers, 1))
        # the original initialises U(0, 0.1) on *unnormalised* adjacencies; our
        # layers are symmetrically normalised, so start from an even average
        nn.init.uniform_(self.weight_b, 0.9 / n_layers, 1.1 / n_layers)

    def merged_adj(self, adjs):
        # sparse equivalent of adj_matrix_weight_merge: sum_l w_l A_l, then A + A^T
        out = adjs[0] * self.weight_b[0]
        for i in range(1, self.n_layers):
            out = out + adjs[i] * self.weight_b[i]
        out = out.coalesce()
        return (out + out.transpose(0, 1)).coalesce()

    def _prop(self, h, adjs):
        """sum_l w_l A_l h, with the sparse matrices kept out of autograd.

        Every layer is symmetric, so merged_adj's (A + A^T) is 2A and the two
        can be swapped: (sum_l w_l A_l) h == sum_l w_l (A_l h).  The swap
        matters at scale.  A sparse operand that requires grad (here only
        because it is multiplied by the learnable weight_b) makes torch build
        a *dense* n x n gradient on the backward pass, which costs O(n^2)
        memory while the forward pass stays sparse.
        """
        total = None
        for i, a in enumerate(adjs):
            term = self.weight_b[i] * torch.spmm(a.detach(), h)
            total = term if total is None else total + term
        return 2.0 * total

    def encode(self, x, adjs):
        u1 = self._prop(x @ self.gc1.weight, adjs) + self.gc1.bias
        h = F.dropout(F.relu(u1), self.dropout, training=self.training)
        u2 = self._prop(h @ self.gc2.weight, adjs) + self.gc2.bias
        return (u1 + u2) / 2


# --------------------------------------------------------------------------
# 4. GCN adapted to multiplex graphs (GCN-avg baseline)
# --------------------------------------------------------------------------
class GCNMuxEncoder(nn.Module):
    needs_pretrain = False

    def __init__(self, in_dim, hid, n_layers, dropout=0.5):
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hid, dropout)
        self.gc2 = GCNLayer(hid, hid, dropout)

    def merged_adj(self, adjs):
        a = adjs[0]
        for adj in adjs[1:]:
            a = a + adj
        return (a / len(adjs)).coalesce()

    def encode(self, x, adjs):
        a = self.merged_adj(adjs)
        return self.gc2(self.gc1(x, a), a)


BACKBONES = {
    "dmgi": DMGIEncoder,
    "hdmi": HDMIEncoder,
    "mhgcn": MHGCNEncoder,
    "gcnmux": GCNMuxEncoder,
}
