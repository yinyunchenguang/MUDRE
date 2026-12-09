"""MuDRE: drift-guided relation editing for multiplex node unlearning.

The method re-fits a small adapter on a *frozen* pre-trained multiplex encoder.
Only backbones whose encoder decomposes into per-relation views are supported
(``han``, ``sehgnn``, ``hdmi``): ``views`` encodes each relation separately and
``fuse`` replays the backbone's own fusion, so a zero-initialised adapter is
exactly the base model at step 0.

Two objectives are optimised for a fixed number of steps, with the best
feasible step selected on a held-out validation split:

* keep  -- KL to the frozen teacher on the retained training nodes, plus a
           normalised logit MSE;
* erase -- per-class, per-coordinate quantile matching of a 3-D prediction
           signature (CE, entropy, margin) against same-class reference nodes
           drawn from validation. Equal weights, no random projection.

The selected adapter must stay within ``f1_tolerance`` of the base model's
validation F1 and within ``ce_increase`` of its validation CE.
"""
import copy
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.stats import wasserstein_distance
from sklearn.metrics import f1_score
from torch import nn

from ..train import get_adjs
from .base import k_hop_nodes



def split_class(idx, y, rng, fraction):
    """Class-stratified split of ``idx`` into two disjoint parts."""
    left, right = [], []
    for c in np.unique(y[idx]):
        z = rng.permutation(idx[y[idx] == c])
        cut = max(1, min(len(z) - 1, int(len(z) * fraction)))
        left.extend(z[:cut])
        right.extend(z[cut:])
    return np.asarray(left), np.asarray(right)


def empty_graph(data):
    """Same node set and features, no edges in any relation."""
    g = copy.copy(data)
    g.raw_adjs = {k: sp.csr_matrix(a.shape, dtype=np.float32)
                  for k, a in data.raw_adjs.items()}
    return g


def forward(model, data, bb, x=None):
    model.eval()
    with torch.no_grad():
        lg, em = model(data.x if x is None else x, get_adjs(data, bb))
    if not torch.isfinite(lg).all():
        raise ValueError('non-finite model output')
    return lg.detach().cpu().numpy(), em.detach().cpu().numpy()


CFG = dict(steps=80, seed=87143, slices=32, shrink_pseudocount=20., kernel_bandwidth=1.,
           reference_std_floor=.1, depth=3, bottleneck=16, experts=3, lr=.003,
           lambda_beh=1., clip=5., f1_tolerance=.03, ce_increase=.10,
           selection_accuracy_weight=1.)
SUPPORTED = ('han', 'sehgnn', 'hdmi')


def signature(lg, y):
    lp = lg.log_softmax(-1)
    ce = -lp.gather(1, y[:, None]).squeeze(1)
    entropy = -(lp.exp() * lp).sum(1)
    mask = F.one_hot(y, lg.shape[1]).bool()
    margin = lp.gather(1, y[:, None]).squeeze(1) - torch.logsumexp(lp.masked_fill(mask, -torch.inf), 1)
    return torch.stack([ce, entropy, margin], 1)


def descriptor(logits, y):
    return torch.cat([signature(logits, y), logits.softmax(1).sort(1).values], 1)


def views(base, x, adjs, bb):
    e = base.encoder
    if bb == 'han':
        return torch.stack([g(x, a) for g, a in zip(e.gcn, e._norms(adjs))], 1)
    if bb == 'sehgnn':
        return torch.stack([mod(q) for mod, q in zip(e.proj, e._feats(x, adjs))], 1)
    if bb == 'hdmi':
        return torch.stack([g(x, a) for g, a in zip(e.gcn_list, adjs)], 1)
    raise ValueError(f'{bb} has no view-decomposable encoder')


def fuse(base, h, bb):
    e = base.encoder
    if bb == 'han':
        return e.att(list(h.unbind(1)))
    if bb == 'sehgnn':
        z = e.norm(h)
        z = e.act(z)
        z = e.fusion(z)
        return e.fc(z.reshape(len(z), -1))
    if bb == 'hdmi':
        return e.combine_att(list(h.unbind(1)))
    raise ValueError(bb)


class RelationBlock(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.down = nn.Linear(dim * 2, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        c = h.mean(1, keepdim=True).expand_as(h)
        return self.up(F.gelu(self.down(torch.cat([h, c], -1))))


class DriftEditor(nn.Module):
    def __init__(self, base, bb, gate, depth, bottleneck, experts):
        super().__init__()
        self.base = copy.deepcopy(base).eval()
        self.bb = bb
        self.depth = depth
        for q in self.base.parameters():
            q.requires_grad_(False)
        self.register_buffer('gate', gate.clone())
        d = base.head.in_features
        l = self.gate.shape[1]
        self.fused = nn.Parameter(torch.zeros(d, d))
        self.fused_bias = nn.Parameter(torch.zeros(d))
        self.register_buffer('selected_expert', torch.tensor(-1, dtype=torch.long))
        self.register_buffer('route_reference', torch.zeros(len(self.gate), experts))
        self.register_buffer('route_projection', torch.eye(d + l + 1))
        self.blocks = nn.ModuleList([RelationBlock(d, bottleneck)])
        self.router = nn.Linear(d + l, experts)
        self.depth_router = nn.Linear(d + l, depth)
        for q in self.router.parameters():
            q.requires_grad_(False)

    def route_input(self, h, gate):
        return torch.cat([h.mean(1), gate], 1)

    def from_views(self, h):
        g = self.gate
        states = []
        cur = h
        for _ in range(self.depth):
            cur = cur + g[:, :, None] * self.blocks[0](cur)
            states.append(cur)
        w = self.depth_router(self.route_input(h, g)).softmax(1)
        hh = (torch.stack(states, 1) * w[:, :, None, None]).sum(1)
        z = fuse(self.base, hh, self.bb)
        zz = z + g.max(1).values[:, None] * (z @ self.fused + self.fused_bias)
        return self.base.head(zz), zz, hh

    def forward(self, x, adjs):
        lg, z, _ = self.from_views(views(self.base, x, adjs, self.bb))
        return lg, z


def fingerprint(model):
    h = __import__('hashlib').sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def setup(base, data, f, bb):
    """Fixed reference pool, relation-drift gate, and teacher outputs."""
    y = data.y.numpy()
    target, rest = split_class(data.val_idx, y, np.random.RandomState(5021), .5)
    select, util = split_class(rest, y, np.random.RandomState(5022), .5)
    fcal, _ = split_class(f, y, np.random.RandomState(99173), .3)
    keep = np.setdiff1d(data.train_idx, f)
    assert not (set(target) | set(select) | set(util)) & set(data.test_idx)
    adjs = get_adjs(data.without_edges(f), bb)
    iso = get_adjs(empty_graph(data), bb)
    with torch.no_grad():
        hs = views(base, data.x, adjs, bb).detach()
        hi = views(base, data.x, iso, bb).detach()
        ho = views(base, data.x, get_adjs(data, bb), bb).detach()
        lg = base.head(fuse(base, hs, bb)).detach()
        il = base.head(fuse(base, hi, bb)).detach()
        np.testing.assert_allclose(lg.numpy(), forward(base, data.without_edges(f), bb)[0],
                                   atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(lg[f].numpy(), il[f].numpy(), atol=2e-5, rtol=2e-5)
        drift = (ho - hs).square().mean(2).sqrt()
        scale = drift[keep].median(0).values.clamp_min(1e-6)
        adaptive = (drift / (drift + scale)).clamp(0, 1)
        adaptive[f] = 1
        mask = torch.zeros(data.num_nodes)
        mask[np.union1d(f, k_hop_nodes(data, f, k=1))] = 1
        uniform = mask[:, None].expand_as(adaptive).clone()
        mean = hi[target].mean(0)
        std = hi[target].std(0, unbiased=False).clamp_min(.1)
        gen = torch.Generator().manual_seed(CFG['seed'])
        directions = F.normalize(torch.randn(hi.shape[1] * hi.shape[2], CFG['slices'], generator=gen), dim=0)
        sig = signature(il, data.y.to(il.device))
        scales = {int(c): sig[select[y[select] == c]].std(0, unbiased=False).clamp_min(.1)
                  for c in np.unique(y[f])}
    return dict(target=target, select=select, util=util, f=f, fcal=fcal, keep=keep, hs=hs, hi=hi,
                teacher=lg, teacher_iso=il, adaptive=adaptive, uniform=uniform, mean=mean, std=std,
                directions=directions, scales=scales)


def observe(model, data, ctx):
    with torch.no_grad():
        lg, _, _ = model.from_views(ctx['hs'])
        il, _, _ = model.from_views(ctx['hi'])
        yy = data.y.numpy()
        yt = data.y.to(il.device)
        sg = signature(il, yt).cpu().numpy()
        refsig = signature(ctx['teacher_iso'], yt).cpu().numpy()
        terms, gaps = [], []
        for c in np.unique(yy[ctx['fcal']]):
            fi = ctx['fcal'][yy[ctx['fcal']] == c]
            ri = ctx['select'][yy[ctx['select']] == c]
            sc = ctx['scales'][int(c)].cpu().numpy()
            terms.append(np.mean([wasserstein_distance(sg[fi, j], refsig[ri, j]) / sc[j] for j in range(3)]))
            gaps.append(abs(float((il[fi].argmax(1) == yt[fi]).float().mean())
                            - float((ctx['teacher_iso'][ri].argmax(1) == yt[ri]).float().mean())))
        idx = ctx['util']
        pred = lg[idx].argmax(1).cpu().numpy()
        dist = float(np.mean(terms))
        gap = float(np.mean(gaps))
        return dict(score=dist + CFG['selection_accuracy_weight'] * gap, distance=dist, accuracy_gap=gap,
                    val_F1_micro=float(f1_score(yy[idx], pred, average='micro', zero_division=0)),
                    val_F1_macro=float(f1_score(yy[idx], pred, average='macro', zero_division=0)),
                    validation_ce=float(F.cross_entropy(lg[idx], yt[idx])))


def feasible(s, b):
    return (all(abs(s['val_F1_' + a] - b['val_F1_' + a]) <= CFG['f1_tolerance'] + 1e-10
                for a in ['micro', 'macro'])
            and s['validation_ce'] <= b['validation_ce'] * (1 + CFG['ce_increase']) + 1e-8)


def covariates(data):
    x = data.x.detach().cpu().double()
    degree = np.column_stack([np.log1p(np.asarray(a.getnnz(axis=1)).ravel()) for a in data.raw_adjs.values()])
    return torch.cat([torch.from_numpy(degree), x.norm(dim=1)[:, None],
                      torch.log1p((x != 0).sum(1).double())[:, None], x.mean(1)[:, None]], 1)


def weighted_quantile(values, weights, quantiles):
    ordered, idx = values.sort(dim=0)
    w = weights[:, None].expand_as(values).gather(0, idx)
    pos = (w.cumsum(0) - .5 * w) / w.sum(0)
    cols = []
    for j in range(values.shape[1]):
        pj, oj = pos[:, j], ordered[:, j]
        cols.append(torch.from_numpy(np.interp(quantiles.numpy(), pj.numpy(), oj.numpy())))
    return torch.stack(cols, 1)


def prepare(data, ctx):
    """Per-coordinate quantile targets from same-class reference nodes.

    References are validation nodes of the deleted nodes' classes. For each
    class, the empirical quantiles of the reference signatures are taken at
    |F_c| equally spaced levels, after scaling each coordinate by its
    within-class standard deviation. Coordinates are weighted equally and no
    random projection is used.
    """
    y = data.y.cpu().numpy()
    original = signature(ctx['teacher_iso'].cpu(), data.y.cpu()).detach()
    targets = {}
    for c in np.unique(y[ctx['f']]):
        fi = ctx['f'][y[ctx['f']] == c]
        ri = ctx['target'][y[ctx['target']] == c]
        scales = original[ri].std(0, unbiased=False).clamp_min(CFG['reference_std_floor'])
        qq = (torch.arange(len(fi), dtype=torch.float32) + .5) / len(fi)
        quantile = torch.quantile(original[ri] / scales, qq, dim=0).detach()
        targets[int(c)] = dict(fi=fi, scale=scales, quantile=quantile)
    return dict(targets=targets)


def objective(model, data, ctx, prep):
    """Keep term: KL + normalised logit MSE. Erase term: per-class,
    per-coordinate matching of the reference quantiles."""
    lg = model.from_views(ctx['hs'])[0]
    il = model.from_views(ctx['hi'])[0]
    keep = F.kl_div(lg[ctx['keep']].log_softmax(1), ctx['teacher'][ctx['keep']].softmax(1),
                    reduction='batchmean')
    keep = keep + ((lg[ctx['keep']] - ctx['teacher'][ctx['keep']]).square()
                   / (1 + ctx['teacher'][ctx['keep']].square().mean())).mean()
    sig = signature(il, data.y.to(il.device))
    terms = []
    for entry in prep['targets'].values():
        z = sig[entry['fi']] / entry['scale'].to(sig.device)
        terms.append((z.sort(0).values - entry['quantile'].to(sig.device)).square().mean())
    return keep, torch.stack(terms).mean()


def train(base, data, f, bb, gate=None):
    """Train the MuDRE adapter and return the model with its training record."""
    t0 = time.perf_counter()
    ctx = setup(base, data, f, bb)
    if gate is not None:
        ctx['adaptive'] = gate
    prep = prepare(data, ctx)
    torch.manual_seed(CFG['seed'])
    model = DriftEditor(base, bb, ctx['adaptive'], CFG['depth'], CFG['bottleneck'], CFG['experts']).eval()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=CFG['lr'])
    initial = observe(model, data, ctx)
    best = (initial['score'], 0, copy.deepcopy(model.state_dict()))
    history = [dict(step=0, feasible=True, **initial)]
    training = []
    for step in range(1, CFG['steps'] + 1):
        opt.zero_grad(set_to_none=True)
        keep, erase = objective(model, data, ctx, prep)
        grads = torch.autograd.grad(keep, params, retain_graph=True, allow_unused=True)
        grads = [torch.zeros_like(q) if g is None else g.detach() for q, g in zip(params, grads)]
        (keep + CFG['lambda_beh'] * erase).backward()
        torch.nn.utils.clip_grad_norm_(params, CFG['clip'], error_if_nonfinite=True)
        before = [q.detach().clone() for q in params]
        opt.step()
        with torch.no_grad():
            delta = [q - a for q, a in zip(params, before)]
            dot = sum((g * d).sum() for g, d in zip(grads, delta))
            nr = sum(g.square().sum() for g in grads)
            conflict = bool(float(dot) > 0 and float(nr) > 1e-16)
            if conflict:
                delta = [d - dot / nr * g for d, g in zip(delta, grads)]
            for q, a, d in zip(params, before, delta):
                q.copy_(a + d)
            actual = sum((g * (q - a)).sum() for q, a, g in zip(params, before, grads))
            assert not conflict or float(actual) <= 2e-6
        obs = observe(model, data, ctx)
        ok = feasible(obs, initial)
        history.append(dict(step=step, feasible=bool(ok), **obs))
        if ok and obs['score'] < best[0] - 1e-12:
            best = (obs['score'], step, copy.deepcopy(model.state_dict()))
        training.append(dict(step=step, retain=float(keep.detach()), erase=float(erase.detach()),
                             conflict=conflict, retain_dot_after=float(actual)))
    model.load_state_dict(best[2])
    assert fingerprint(model.base) == fingerprint(base)
    record = dict(method='mudre', selected=dict(step=best[1]), baseline=initial,
                  selected_statistics=observe(model, data, ctx), candidates=history,
                  training=training, oracle_access=False, config=dict(CFG),
                  seconds=time.perf_counter() - t0)
    return model, record


def run_unit(base, data, forget, bb):
    model, record = train(base, data, np.asarray(forget), bb)
    lg, _ = forward(model, data.without_edges(np.asarray(forget)), bb)
    return model, lg, record
