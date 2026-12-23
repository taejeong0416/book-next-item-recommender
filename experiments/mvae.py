"""Mult-VAE 점수 열. 이력 전체를 순서 없이 넣는 autoencoder를 fold마다 학습해
후보 점수와 순위를 45열 신경망(plrrestwide) 입력에 더한다.

서버: CUDA_VISIBLE_DEVICES=N python -u -m experiments.mvae tune results/rerank3         (fold5 격자, fold7 재확인. results/mvae/select.json)
      FOLDS=136 CUDA_VISIBLE_DEVICES=N python -u -m experiments.mvae cols results/rerank3 (seed 0-2 평균 점수를 cand{k}_side_mvae.pkl에 쓴다. fold0은 제출용이다)
      CUDA_VISIBLE_DEVICES=N python -u -m experiments.mvae fit results/rerank3          (열을 더한 신경망 plrrestmvwide)
      GAPF=alp14l100 python -u -m experiments.mvae judge results/rerank3                (results/plrnn/judge_mv.json)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from experiments.rerank import GROUPS, read_cand
from src.data import load_books, load_interactions
from src.split import leave_last_out

COLS = ["mv_score", "mv_rank", "mv_l5", "mv_l5_rank", "mv_l5_diff"]
NEW = "plrrestmvwide"
OUT = Path("results/mvae")
JUDGE_SET = Path("results/plrnn/judge_set.json")
SETTINGS = {1: dict(EPOCHS=5), 2: dict(DROP=0.4), 3: dict(EPOCHS=5, DROP=0.4), 4: dict(WD=0.1)}  # run_search.sh 13절과 같은 설정
HID, LAT, DROPIN, LR = 600, 200, 0.5, 1e-3
BETAS, BATCHES = (0.0, 0.1, 0.2, 0.5, 1.0), (128, 256, 512, 1024)
ANNEAL, EPOCHS, EVERY, WAIT = 30, 200, 10, 3
MAX_BATCH = 6
TOP = 3
SEEDS = range(3)
LAST = 5
CHUNK = 2048


def matrix(hist, nu, ni, last=None):
    if last:
        hist = hist[hist.groupby("user_id").cumcount(ascending=False) < last]
    x = sp.csr_matrix((np.ones(len(hist), np.float32), (hist.user_id, hist.book_id)), shape=(nu, ni))
    x.data[:] = 1
    return x


def dense(x, rows):
    import torch
    s = x[rows]
    r = np.repeat(np.arange(len(rows)), np.diff(s.indptr))
    d = torch.zeros(s.shape, device="cuda")
    d[torch.as_tensor(r, device="cuda"), torch.as_tensor(s.indices, dtype=torch.long, device="cuda")] = 1
    return d


def train(x, beta, bs, epochs, seed, target=None):
    """epochs까지 학습한 모델. target을 주면 EVERY epoch마다 NDCG@20을 재고 WAIT번 오르지 않으면 멈추며, (최고 점수, 그 epoch)를 돌려준다"""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class VAE(nn.Module):
        def __init__(self, ni):
            super().__init__()
            self.e1, self.e2 = nn.Linear(ni, HID), nn.Linear(HID, 2 * LAT)
            self.d1, self.d2 = nn.Linear(LAT, HID), nn.Linear(HID, ni)

        def forward(self, b):
            h = F.dropout(F.normalize(b, dim=1), DROPIN, self.training)
            mu, lv = self.e2(torch.tanh(self.e1(h))).chunk(2, 1)
            z = mu + torch.randn_like(mu) * (lv / 2).exp() if self.training else mu
            return self.d2(torch.tanh(self.d1(z))), mu, lv

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = VAE(x.shape[1]).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=LR, fused=True)
    users = np.flatnonzero(np.diff(x.indptr))
    best = (-1.0, 0)
    for ep in range(1, epochs + 1):
        net.train()
        w = beta * min(1.0, ep / ANNEAL)
        order = rng.permutation(users)
        for i in range(0, len(order), bs):
            b = dense(x, order[i:i + bs])
            lg, mu, lv = net(b)
            nll = -(F.log_softmax(lg, 1) * b).sum(1).mean()
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            (nll + w * kl).backward()
            opt.step()
        if target is not None and ep % EVERY == 0:
            v = ndcg(net, x, target)
            print(f"  β {beta} batch {bs} epoch {ep}: NDCG@20 {v:.5f}", flush=True)
            if v > best[0]:
                best = (v, ep)
            elif ep - best[1] >= WAIT * EVERY:
                break
    return net.eval(), best


def logits(net, x, seen, rows):
    """본 책을 뺀 log softmax"""
    import torch
    with torch.no_grad():
        lg = net(dense(x, rows))[0].masked_fill(dense(seen, rows) > 0, -torch.inf)
        return torch.log_softmax(lg, 1)


def ndcg(net, x, target):
    import torch
    net.eval()
    u, t, s = target.index.to_numpy(), target.to_numpy(), 0.0
    for i in range(0, len(u), CHUNK):
        lp = logits(net, x, x, u[i:i + CHUNK])
        r = (lp > lp.gather(1, torch.as_tensor(t[i:i + CHUNK], device="cuda")[:, None])).sum(1) + 1
        s += torch.where(r <= 20, 1 / torch.log2(r + 1.0), 0.0).sum().item()
    return s / len(u)


def tune(_):
    df, ni = load_interactions(), len(load_books())
    nu = df.user_id.max() + 1
    x5, t5 = leave_last_out(df, 5)
    x5, res = matrix(x5, nu, ni), {}

    def one(beta, bs):
        res[beta, bs] = train(x5, beta, bs, EPOCHS, 0, t5)[1]
        print(f"fold5 β {beta} batch {bs}: {res[beta, bs][0]:.5f}, epoch {res[beta, bs][1]}", flush=True)

    for beta in BETAS:
        one(beta, BATCHES[1])
    beta = max(res, key=res.get)[0]
    for bs in BATCHES:
        if (beta, bs) not in res:
            one(beta, bs)
    tried = list(BATCHES)
    while len(tried) < MAX_BATCH:
        bs = max(tried, key=lambda b: res[beta, b])
        if bs not in (min(tried), max(tried)):
            break
        # 끝값이 골라지면 그쪽으로 두 배 넓힌다
        tried.append(bs // 2 if bs == min(tried) else bs * 2)
        one(beta, tried[-1])
    x7, t7 = leave_last_out(df, 7)
    x7, mean = matrix(x7, nu, ni), {}
    for beta, bs in sorted(res, key=res.get, reverse=True)[:TOP]:
        v5, ep = res[beta, bs]
        v7 = ndcg(train(x7, beta, bs, ep, 0)[0], x7, t7)
        mean[beta, bs, ep] = (v5 + v7) / 2
        print(f"fold7 β {beta} batch {bs} epoch {ep}: {v7:.5f}, fold5 {v5:.5f}", flush=True)
    s = max(mean, key=mean.get)
    json.dump(dict(zip(("beta", "bs", "epochs"), s)), open(OUT / "select.json", "w"))
    print("고른 설정", s, flush=True)


def rank(cu, v):
    """사용자 안 순위(높은 점수가 1)"""
    o = np.lexsort((-v, cu))
    st = np.flatnonzero(np.r_[True, np.diff(cu) != 0])
    r = np.empty(len(v), np.float32)
    r[o] = np.arange(len(v)) - np.repeat(st, np.diff(np.r_[st, len(v)])) + 1
    return r


def score(net, x, seen, users, cu, cb):
    import torch
    out = np.empty(len(cb), np.float32)
    for a in range(0, len(users), CHUNK):
        lo, hi = np.searchsorted(cu, [a, a + CHUNK])
        lp = logits(net, x, seen, users[a:a + CHUNK])
        out[lo:hi] = lp[torch.as_tensor(cu[lo:hi] - a, device="cuda"), torch.as_tensor(cb[lo:hi], device="cuda")].cpu().numpy()
    return out


def cols(src):
    cfg = json.load(open(OUT / "select.json"))
    df, ni = load_interactions(), len(load_books())
    nu = df.user_id.max() + 1
    for k in map(int, os.environ["FOLDS"]):
        hist = leave_last_out(df, k)[0] if k else df
        x, xl = matrix(hist, nu, ni), matrix(hist, nu, ni, LAST)
        users = np.load(src / f"y{k}.npz")["users"]
        c = read_cand(src, k, ["u", "book"])
        cu, cb = c.u.to_numpy(np.int64), c.book.to_numpy(np.int64)
        assert (np.diff(cu) >= 0).all()
        full, last = np.zeros(len(c)), np.zeros(len(c))
        for seed in SEEDS:
            net = train(x, cfg["beta"], cfg["bs"], cfg["epochs"], seed)[0]
            full += score(net, x, x, users, cu, cb) / len(SEEDS)
            last += score(net, xl, x, users, cu, cb) / len(SEEDS)
        assert np.isfinite(full).all() and np.isfinite(last).all()
        c[COLS[0]], c[COLS[2]] = full.astype(np.float32), last.astype(np.float32)
        c[COLS[1]], c[COLS[3]] = rank(cu, full), rank(cu, last)
        c[COLS[4]] = (last - full).astype(np.float32)
        f = src / f"cand{k}_side_mvae.pkl"
        c.to_pickle(f"{f}.tmp")
        os.replace(f"{f}.tmp", f)
        msg = ""
        if k:
            lab = read_cand(src, k, ["label"]).label.to_numpy() == 1
            msg = f", 정답 행 순위 중앙값 전체 {np.median(c.mv_rank[lab]):.0f}, 끝 {LAST}권 {np.median(c.mv_l5_rank[lab]):.0f}"
        print(f"fold{k} Mult-VAE 열 {len(c):,}행{msg}", flush=True)


def base():
    """비교 기준 완성본의 신경망과 가중. judge_set.json이 통과했으면 고른 구성이다"""
    from experiments.nnsub import ok
    r = json.load(open(JUDGE_SET)) if JUDGE_SET.exists() else None
    return (tuple(r["net"]), r["w"]) if r and ok(r["판정"]) else (("plr", "plrrestwide"), 0.6)


def fit(src, group="mvae", cols=COLS, arch="restmv"):
    """group 열 묶음을 더한 45열 신경망."""
    from experiments import plrnn as P
    GROUPS[group] = cols
    P.REST = [*P.REST, group]
    m = base()[0][-1]
    s = SETTINGS[int(m[1:])] if m[1:].isdigit() else {}
    for a, v in s.items():
        setattr(P, a, v)
    print("비교 기준의 마지막 신경망", m, "설정", s, flush=True)
    P.fit(src, arch=arch, wide=True)


def judge(src, new=NEW, out="results/plrnn/judge_mv.json"):
    import experiments.restsub as R
    P, S = R.P, R.S
    ref, w0 = base()

    def files(m):
        if m[1:].isdigit():
            return [f"plrrestwide_s{30 * int(m[1:]) + s}" for s in SEEDS]
        return [f"{m}{f'_s{s}' if s else ''}" for s in range(6 if m == "plr" else 3)]

    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in S.split2(src, n[2]))
    u, l, z = {}, {}, {}
    for k in (1, 2):
        u[k], l[k] = S.rows(k)
        for m in {*ref, "plr", new, P.BASE}:
            z[k, m] = sum(S.user_z(u[k], np.load(src / f"fold{k}_{f}_pred.npy"), n[k]) for f in files(m)) / len(files(m))

    def ev(k, c, w):
        return S.metrics(S.pos_rank(u[k], l[k], w * sum(z[k, m] for m in c) / len(c) + (1 - w) * z[k, P.BASE], n[k]))

    nets = list(dict.fromkeys([(*ref[:-1], new), (*ref, new), ("plr", new)]))
    a = {(c, i): ev(2, c, i / 10)["ndcg"][a_users].mean() for c in nets for i in range(10 + 1)}
    for c in nets:
        print(f"{'+'.join(c)} fold2 A: " + ", ".join(f"{i / 10:.1f} {a[c, i]:.5f}" for i in range(10 + 1)), flush=True)
    c, i = max(a, key=a.get)
    r = {k: ev(k, ref, w0) for k in (1, 2)}
    rep = {"net": c, "w": i / 10, "ref": ref, "ref_w": w0}
    for key, q, w in (("판정", c, i / 10), *(("참고 " + "+".join(x), x, w0) for x in nets)):
        f1, f2 = S.cmp([ev(1, q, w)], [r[1]]), S.cmp([ev(2, q, w)], [r[2]], b_users)
        rep[key] = {"fold1": f1, "fold2_b": f2}
        print(f"JM {key} {'+'.join(q)} 가중 {w:.1f}, {'+'.join(ref)} 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
              f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}, fold1 recall@20 {f1['recall']['mean']:+.5f}", flush=True)
    json.dump(rep, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"tune": tune, "cols": cols, "fit": fit, "judge": judge}[sys.argv[1]](Path(sys.argv[2]))
