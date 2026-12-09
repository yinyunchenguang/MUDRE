import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

def accuracy(logits, y, idx):
    logits = logits.detach()
    if len(idx) == 0:
        return float("nan")
    pred = logits[idx].argmax(-1)
    return float((pred == y[idx]).float().mean())

def _attack_features(logits, y):
    logits = logits.detach()
    logp = F.log_softmax(logits, -1)
    loss = -logp.gather(1, y.view(-1, 1)).squeeze(1)
    prob = logp.exp()
    maxp = prob.max(-1).values
    ent = -(prob * logp).sum(-1)
    return torch.stack([loss, maxp, ent], -1).cpu().detach().cpu().numpy()

def _matched_control(y, members, cand, rng):
    out = []
    for c in np.unique(y[members].detach().cpu().numpy()):
        need = int((y[members] == c).sum())
        pool = cand[(y[cand] == c).detach().cpu().numpy()]
        if len(pool) == 0:
            pool = cand
        out.append(rng.choice(pool, need, replace=len(pool) < need))
    return np.concatenate(out)

def mia_auc(logits, y, member_idx, nonmember_idx, seed=0, repeats=5, matched=True):
    member_idx = np.asarray(member_idx)
    rng = np.random.RandomState(seed)
    if matched:
        nonmember_idx = _matched_control(y, torch.from_numpy(member_idx),
                                         np.asarray(nonmember_idx), rng)
    feats = _attack_features(logits, y)
    xm = feats[member_idx]
    xn = feats[nonmember_idx]
    X = np.concatenate([xm, xn])
    lab = np.concatenate([np.ones(len(xm)), np.zeros(len(xn))])
    aucs = []
    for _ in range(repeats):
        perm = rng.permutation(len(lab))
        cut = len(lab) // 2
        tr, te = perm[:cut], perm[cut:]
        if len(np.unique(lab[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=500).fit(X[tr], lab[tr])
        aucs.append(roc_auc_score(lab[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)) if aucs else float("nan")

def fidelity(logits_u, logits_r, idx):
    logits_u, logits_r = logits_u.detach(), logits_r.detach()
    if len(idx) == 0:
        return float("nan"), float("nan")
    agree = (logits_u[idx].argmax(-1) == logits_r[idx].argmax(-1)).float().mean().item()
    pu = F.softmax(logits_u[idx], -1)
    pr = F.softmax(logits_r[idx], -1)
    cos = F.cosine_similarity(pu, pr, dim=-1).mean().item()
    return float(agree), float(cos)

def micro_f1(logits, y, idx):
    logits = logits.detach()
    if len(idx) == 0:
        return float("nan")
    pred = logits[idx].argmax(-1).detach().cpu().numpy()
    return float(f1_score(y[idx].detach().cpu().numpy(), pred, average="micro"))

def macro_f1(logits, y, idx):
    logits = logits.detach()
    if len(idx) == 0:
        return float("nan")
    pred = logits[idx].argmax(-1).detach().cpu().numpy()
    return float(f1_score(y[idx].detach().cpu().numpy(), pred, average="macro"))

def activation_distance(logits_u, logits_r, idx):
    idx = np.asarray(idx)
    if len(idx) == 0:
        return float("nan")
    i = torch.from_numpy(idx)
    pu = F.softmax(logits_u.detach()[i], -1)
    pr = F.softmax(logits_r.detach()[i], -1)
    return float(((pu - pr) ** 2).sum(-1).mean().sqrt())

def fcp(logits, y, idx):
    idx = np.asarray(idx)
    if len(idx) == 0:
        return float("nan")
    p = F.softmax(logits.detach()[torch.from_numpy(idx)], -1)
    return float(p.gather(1, y[torch.from_numpy(idx)].view(-1, 1)).mean())

def fentropy(logits, idx):
    idx = np.asarray(idx)
    if len(idx) == 0:
        return float("nan")
    logp = F.log_softmax(logits.detach()[torch.from_numpy(idx)], -1)
    return float(-(logp.exp() * logp).sum(-1).mean())

def fagree(logits_u, logits_r, idx):
    idx = np.asarray(idx)
    if len(idx) == 0:
        return float("nan")
    i = torch.from_numpy(idx)
    a = logits_u.detach()[i].argmax(-1)
    b = logits_r.detach()[i].argmax(-1)
    return float((a == b).float().mean())

def unlearning_score(f1_micro, f1_retrain, frr):
    if any(v is None or v != v for v in (f1_micro, f1_retrain, frr)):
        return float("nan")
    retention = min(1.0, f1_micro / max(f1_retrain, 1e-9))
    forgetting = min(1.0, max(0.0, 1.0 - frr))
    return float(retention * forgetting)

def forget_quality(logits, base_logits, y, idx):
    idx = np.asarray(idx)
    if len(idx) == 0:
        return float("nan")
    yv = y[torch.from_numpy(idx)]
    known = base_logits.detach()[torch.from_numpy(idx)].argmax(-1) == yv
    if known.sum() == 0:
        return float("nan")
    erased = logits.detach()[torch.from_numpy(idx)].argmax(-1) != yv
    return float((erased & known).sum() / known.sum())

def js_forget(logits_u, logits_r, idx):
    if len(idx) == 0:
        return float("nan")
    pu = F.softmax(logits_u.detach()[idx], -1)
    pr = F.softmax(logits_r.detach()[idx], -1)
    m = 0.5 * (pu + pr)
    kl = lambda p, q: (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1)
    return float((0.5 * kl(pu, m) + 0.5 * kl(pr, m)).mean())

def summarize(logits, data, forget_idx, retrain_logits=None, base_logits=None,
              train_idx=None):
    forget_idx = np.asarray(forget_idx)
    test_idx = np.asarray(data.test_idx)
    train_idx = np.asarray(data.train_idx if train_idx is None else train_idx)
    retain_idx = np.setdiff1d(train_idx, forget_idx)
    f_idx = torch.from_numpy(forget_idx)
    out = {
        "F1_micro": micro_f1(logits, data.y, torch.from_numpy(test_idx)),
        "F1_macro": macro_f1(logits, data.y, torch.from_numpy(test_idx)),
        "FA": accuracy(logits, data.y, f_idx),
        "FCP": fcp(logits, data.y, forget_idx),
        "FEnt": fentropy(logits, forget_idx),
        "TA": accuracy(logits, data.y, torch.from_numpy(test_idx)),
        "RA": accuracy(logits, data.y, torch.from_numpy(retain_idx)),
    }
    if data.num_classes == 2 and len(test_idx):
        prob = torch.softmax(logits.detach()[torch.from_numpy(test_idx)], -1)[:, 1]
        out["AUC"] = float(roc_auc_score(data.y.detach().cpu().numpy()[test_idx], prob.detach().cpu().numpy()))
    fa_retrain = None
    if retrain_logits is not None:
        fa_retrain = accuracy(retrain_logits, data.y, f_idx)
        out["FA_retrain"] = fa_retrain
        agree, cos = fidelity(logits, retrain_logits, torch.from_numpy(test_idx))
        out["fidelity_agree"] = agree
        out["fidelity_cos"] = cos
        out["JSF"] = js_forget(logits, retrain_logits, f_idx)
        out["FAgree"] = fagree(logits, retrain_logits, forget_idx)
        out["AD_f"] = activation_distance(logits, retrain_logits, forget_idx)
        out["AD_r"] = activation_distance(logits, retrain_logits, test_idx)
    if base_logits is not None and fa_retrain is not None:
        fa_base = accuracy(base_logits, data.y, f_idx)
        denom = fa_base - fa_retrain
        out["EFA"] = out["FA"] - fa_retrain
        out["FA_base"] = fa_base
        frr_floor = float(1.0 / max(len(forget_idx), 1) ** 0.5)
        out["FRR_denom"] = denom
        out["FRR_valid"] = bool(denom > max(frr_floor, 0.05))
        out["FRR"] = (out["FA"] - fa_retrain) / denom if out["FRR_valid"] else float("nan")
        out["FQ"] = forget_quality(logits, base_logits, data.y, forget_idx)
    return out
