"""Run one node-unlearning request: Retrain, MuDRE, and their distances.

A request deletes ``ratio`` of the training nodes, class-stratified, and every
incident edge of those nodes in every relation layer.  All models are evaluated
on the cleaned graph; the gold reference is a model retrained from scratch on
the cleaned graph.

Usage
-----
    python3 run.py --dataset acm --backbone han --seed 1 --ratio 0.1
    python3 run.py --dataset dblp --backbone hdmi --methods mudre   # skip retrain

Output: a JSON record plus a one-line-per-method table on stdout.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from muxbench.data import load
from muxbench.metrics import mia_auc, summarize
from muxbench.train import fit, get_adjs
from muxbench.unlearn import mudre
from muxbench.unlearn.base import select_forget, train_from_scratch

CFG = dict(hid=32, dropout=0.3, lr=0.02, wd=5e-4, epochs=120, patience=30,
           pretrain_lr=1e-3, pretrain_epochs=60, pretrain_patience=20,
           shard_pretrain_epochs=40, target_class=False, class_weight='auto')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/processed')
    ap.add_argument('--dataset', default='acm', choices=['acm', 'dblp', 'amazon'])
    ap.add_argument('--backbone', default='han', choices=['han', 'hdmi'])
    ap.add_argument('--seed', type=int, default=1,
                    help='model seed and request seed (1 is the shipped default)')
    ap.add_argument('--ratio', type=float, default=0.1,
                    help='fraction of training nodes to delete')
    ap.add_argument('--methods', default='base,retrain,mudre')
    ap.add_argument('--out', default='runs')
    a = ap.parse_args()
    methods = [m.strip() for m in a.methods.split(',') if m.strip()]
    cfg = dict(CFG, backbone=a.backbone)

    data = load(a.data, a.dataset)
    t0 = time.perf_counter()
    base = fit(a.backbone, data, cfg, seed=a.seed)
    base_s = time.perf_counter() - t0
    with torch.no_grad():
        base_logits = base(data.x, get_adjs(data, a.backbone))[0]

    forget = select_forget(data, a.ratio, seed=a.seed)
    served = data.without_edges(forget)
    keep = np.setdiff1d(data.train_idx, forget)
    print(f'{a.dataset}/{a.backbone} seed {a.seed} ratio {a.ratio:g}: '
          f'{len(forget)} nodes deleted (of {len(data.train_idx)} training nodes)')

    out = dict(dataset=a.dataset, backbone=a.backbone, seed=a.seed,
               ratio=a.ratio, n_forget=int(len(forget)),
               base_seconds=round(base_s, 2), methods={})

    retrain_logits = None
    if 'retrain' in methods:
        t0 = time.perf_counter()
        retrain = train_from_scratch(served, cfg, train_idx=keep, seed=a.seed)
        dt = time.perf_counter() - t0
        with torch.no_grad():
            retrain_logits = retrain(served.x, get_adjs(served, a.backbone))[0]
        out['methods']['retrain'] = summarize(retrain_logits, served, forget)
        out['methods']['retrain']['MIA'] = mia_auc(
            retrain_logits, served.y, forget, np.asarray(served.test_idx), seed=a.seed)
        out['methods']['retrain']['seconds'] = round(dt, 2)

    if 'base' in methods:
        out['methods']['base'] = summarize(base_logits, served, forget)
        out['methods']['base']['MIA'] = mia_auc(
            base_logits, served.y, forget, np.asarray(served.test_idx), seed=a.seed)

    if 'mudre' in methods:
        t0 = time.perf_counter()
        model, logits_np, record = mudre.run_unit(base, data, forget, a.backbone)
        dt = time.perf_counter() - t0
        logits = torch.from_numpy(logits_np)
        out['methods']['mudre'] = summarize(logits, served, forget, retrain_logits,
                                          base_logits)
        out['methods']['mudre']['MIA'] = mia_auc(
            logits, served.y, forget, np.asarray(served.test_idx), seed=a.seed)
        out['methods']['mudre']['seconds'] = round(dt, 2)
        out['methods']['mudre']['selected_step'] = record['selected']['step']

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'{a.dataset}_{a.backbone}_s{a.seed}_r{a.ratio:g}.json')
    with open(path, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"{'method':9s} {'F1_mic':>7s} {'F1_mac':>7s} {'FA':>6s} {'D_FA':>6s} "
          f"{'MIA':>6s} {'D_MIA':>6s} {'sec':>7s}")
    for name in ('retrain', 'base', 'mudre'):
        m = out['methods'].get(name)
        if m is None:
            continue
        dfa = abs(m['FA'] - out['methods']['retrain']['FA']) * 100 \
            if 'retrain' in out['methods'] else float('nan')
        dmia = abs(m['MIA'] - out['methods']['retrain']['MIA']) * 100 \
            if 'retrain' in out['methods'] else float('nan')
        print(f"{name:9s} {100*m['F1_micro']:7.2f} {100*m['F1_macro']:7.2f} "
              f"{100*m['FA']:6.2f} {dfa:6.2f} {100*m['MIA']:6.2f} {dmia:6.2f} "
              f"{m.get('seconds', 0):7.1f}")
    print(f'saved {path}')


if __name__ == '__main__':
    main()
