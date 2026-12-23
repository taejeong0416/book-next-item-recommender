"""PLR 신경망 reranker.

수치 feature마다 주기 함수 embedding(PLR, Gorishniy et al., NeurIPS 2022)을 배우고, 후보를 하나씩 MLP로 채점해
사용자 안 후보 목록의 softmax CE로 학습한다. 입력은 alp14l100sp와 같은 열이고 학습 fold 3, 4, 6(정답이 후보에 있는 사용자),
fold2 early stopping, fold1 채점은 experiments/rerank.py fit과 같은 틀이다. 예측은 후보 표 행 순서 그대로
fold{1,2}_plr{seed}_pred.npy로 남겨 experiments/gap_prior2.py가 읽는다.

서버: python -u -m experiments.plrnn fit results/rerank3     (σ를 seed 0의 fold2 점수로 고르고 그 σ로 seed 0-2를 낸다. 이름 plr)
      python -u -m experiments.plrnn fitkd results/rerank3   (정답 CE에 GBDT 증류 CE를 λ 비율로 섞는다. λ를 같은 방법으로 고른다. 이름 plrkd)
      python -u -m experiments.plrnn judge results/rerank3   (GAPF=alp14l100. alp14l100sp와 섞어 판정값을 낸다)
      python -u -m experiments.plrnn sub results/rerank3 0,2,4   (제출 학습. fold 1, 2, 4로 학습해 submissions/cache/member_plr_s{seed}_test.npy를 쓴다)
      python -u -m experiments.plrnn fitset results/rerank3  (MLP 점수에 목록 안 self-attention 점수를 더한 판. 이름 plrset)
      python -u -m experiments.plrnn fitrel results/rerank3  (열마다 목록 안 상대값을 입력에 더한 판. 이름 plrrel)
      python -u -m experiments.plrnn fitmore results/rerank3 (plr seed 3-5. 신경망 수를 맞춘 대조판에 쓴다)
      python -u -m experiments.plrnn fitwide results/rerank3 (GBDT 위에서 닫은 WIDE 열을 더한 판. 이름 plrwide)
      python -u -m experiments.plrnn fitfold results/rerank3 2346  (학습 fold를 바꿔 고정 epoch로 학습하고 fold1을 채점한다. 이름 plr2346)
      python -u -m experiments.plrnn judge2 results/rerank3 plrset,plrrel judge2  (GAPF=alp14l100. 새 판을 섞은 완성본을 신경망 수를 맞춘 plr 완성본과 견준다)
      python -u -m experiments.plrnn judgef results/rerank3  (plr2346 완성본을 plr234 완성본과 fold1에서 견준다)
LISTS, EPOCHS는 표본 실행에서 학습 목록 수와 epoch 수를 줄인다.
"""
import copy
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.gap_prior import T_GRID, cmp, metrics, rows, split2, usoftmax
from experiments.gap_prior2 import pos_rank, user_rank, user_z
from experiments.rerank import GROUPS, read_cand

FEAT_GROUPS = "model item user pair prev trans cmp eall bpa bpb bpc lser sas14 efull cfull lead ptail anext serpath".split()
# 후보 표에 있지만 GBDT 위에서 기여가 없어 쓰지 않는 묶음
WIDE = "sas17 sas17a lgen lfr lmisc lrule lser2 lstem ugapx img nest tg cefull mhit coc bpd".split()
# test 표에 없는 열
REST = "gru a2full a2fs upop csls ctail ical".split()
BASE = "alp14l100sp"
SEEDS = ("", "_s1", "_s2")
TRAIN = (3, 4, 6)
SUB = (1, 2, 4)
SUB_SIGMA = 0.03
SUB_EPOCH = 6
CLIP = 6
K = 16
D = 16
H = 1024
DROP = 0.2
SIGMAS = (0.03, 0.1, 0.3)
MAX_SIGMA = 5
SIGMA = 0.1
LAMS = (0.25, 0.5, 0.75, 1.0)
LR = 1e-3
WD = 1e-4
WARM = 0.1
EMA = 0.999
EMA_WARM = 10
EPOCHS = int(os.environ.get("EPOCHS", "8"))
BATCH = 128
CHUNK = 100000
COLS = 32
SET_D = 128
SET_HEADS = 4
SET_LAYERS = 2
# DCN-v2 저랭크 cross 층
DCN_L = 2
DCN_R = 64
# seed마다 가리는 열 묶음 비율
GROUP_DROP = 0.3
DROP_SEED = 1000
# TabM-mini member 수. 표본 실행에서 GPU 메모리가 모자라면 줄인다
TABM_K = int(os.environ.get("TABM_K", "4"))


def load(src, k, stat=None, train=False, kd=False, groups=FEAT_GROUPS):
    """fold k 후보 표의 열(sign x log1p, 표준화, ±CLIP 자르기, 결측은 NaN, fp16)과 사용자별 행 구간. stat이 없으면 이 fold의 열 평균과 표준편차를 쓴다.
    train이면 정답이 후보에 있는 사용자만 남기고, kd면 cross-fit GBDT 점수를 함께 읽는다"""
    feats = list(dict.fromkeys(f for g in groups for f in GROUPS[g]))
    c = read_cand(src, k, ["u", "book", "label", *feats])
    perm = None
    if os.environ.get("NEWROWS"):
        # 처음 읽는 저자 새 행을 붙이고 사용자 순으로 정렬한다. 예측은 perm으로 기존 행 다음 새 행 순서로 되돌린다
        import pandas as pd
        new = pd.read_pickle(src / f"cand{k}_new.pkl")
        c = pd.concat([c, new.reindex(columns=c.columns)], ignore_index=True)
        perm = np.argsort(c.u.to_numpy(), kind="stable")
        c = c.iloc[perm].reset_index(drop=True)
    t = None
    if kd:
        # 같은 fold를 빼고 학습한 GBDT(alp14 cross-fit) 점수
        t = np.load(src / f"fold{k}_alp14cf{k}_pred.npy")
        assert len(t) == len(c)
    keep = c.groupby("u").label.transform("max").to_numpy() == 1 if train else slice(None)
    t = t[keep] if kd else None
    u = c.u.to_numpy(np.int64)[keep]
    assert (np.diff(u) >= 0).all()
    x = np.empty((len(u), len(feats)), np.float16)
    # 열을 하나씩 x에 흩어 쓰면 느려서 모아 쓴다
    buf = np.empty((COLS, len(u)), np.float16)
    first, stat = stat is None, stat or ([], [])
    for j, f in enumerate(feats):
        # float16은 log1p 값 7.6(출간 연도)을 0.004 간격으로만 담아, 표준화까지 float64로 하고 나서 줄인다
        v = c[f].to_numpy(np.float64)[keep]
        v = np.where(np.isfinite(v), np.sign(v) * np.log1p(np.abs(v)), np.nan)
        if first:
            stat[0].append(np.nan_to_num(np.nanmean(v)))
            stat[1].append(np.nan_to_num(np.nanstd(v)) + 1e-6)
        i = j % COLS
        buf[i] = np.clip((v - stat[0][j]) / stat[1][j], -CLIP, CLIP)
        if i == COLS - 1 or j == len(feats) - 1:
            x[:, j - i:j + 1] = buf[:i + 1].T
    s = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    return dict(x=x, u=u, book=c.book.to_numpy()[keep], l=c.label.to_numpy(np.int8)[keep] if "label" in c else None, t=t, s=s, e=np.r_[s[1:], len(u)], stat=stat, perm=None if train else perm)


def fit(src, kd=False, sub=(), arch="", wide=False, seeds=range(3), folds=(), target=0):
    """sub에 seed를 주면 제출 학습이다. SUB fold로 SUB_EPOCH까지 학습해 test 후보(cand0)를 채점한다.
    folds와 target을 주면 그 fold로 학습해 target fold를 채점한다. wide면 WIDE 열을 더한다.
    arch는 후보끼리 견주는 정보를 넣는 방법이다(set 목록 안 self-attention, rel 목록 안 상대값). rest로 시작하면 REST 열을 더한다"""
    import torch
    from torch import nn

    groups = FEAT_GROUPS + WIDE * wide + REST * arch.startswith("rest")
    if sub and not target:
        # 다시 돌려 같은 제출이 나오게 결정적 연산만 쓴다(사슬이 CUBLAS_WORKSPACE_CONFIG를 준다)
        torch.use_deterministic_algorithms(True)

    class PLR(nn.Module):
        def __init__(self, sigma):
            super().__init__()
            f = x.shape[1] * (1 + (arch == "rel"))
            self.c = nn.Parameter(torch.randn(f, K) * sigma)
            self.w = nn.Parameter(torch.randn(f, 2 * K, D) / np.sqrt(2 * K))
            self.b = nn.Parameter(torch.zeros(f, D))
            self.mlp = nn.Sequential(nn.Linear(f * D, H), nn.GELU(), nn.Dropout(DROP),
                                     nn.Linear(H, H // 2), nn.GELU(), nn.Dropout(DROP))
            self.head = nn.Linear(H // 2, 1)
            if "dcn" in arch:
                # U가 0에서 시작해 처음에는 cross 층이 입력을 그대로 넘긴다
                d = f * D
                self.V = nn.ParameterList([nn.Parameter(torch.randn(d, DCN_R) / np.sqrt(d)) for _ in range(DCN_L)])
                self.U = nn.ParameterList([nn.Parameter(torch.zeros(DCN_R, d)) for _ in range(DCN_L)])
                self.cb = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(DCN_L)])
            if "drop" in arch:
                self.register_buffer("mask", torch.ones(f))
            if "tabm" in arch:
                # TabM-mini: 펼친 embedding에 member별 곱셈 adapter, member별 head(TabM, ICLR 2025)
                b = 1 / np.sqrt(H // 2)
                self.R = nn.Parameter(torch.randn(TABM_K, f * D))
                self.hw = nn.Parameter(torch.empty(TABM_K, H // 2).uniform_(-b, b))
                self.hb = nn.Parameter(torch.empty(TABM_K).uniform_(-b, b))
            if arch == "set":
                self.proj = nn.Linear(H // 2, SET_D)
                lay = nn.TransformerEncoderLayer(SET_D, SET_HEADS, 2 * SET_D, DROP, "gelu", batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(lay, SET_LAYERS, enable_nested_tensor=False)
                self.out = nn.Sequential(nn.LayerNorm(SET_D), nn.Linear(SET_D, 1))

        def forward(self, x, seg):
            z = x.float().nan_to_num(0.0)
            if "drop" in arch:
                z = z * self.mask
            cnt = torch.bincount(seg)
            if arch == "rel":
                def mean(v):
                    return (torch.zeros(len(cnt), v.shape[1], device=v.device).index_add(0, seg, v) / cnt[:, None])[seg]

                d = z - mean(z)
                z = torch.cat([z, (d / (mean(d * d) + 1e-6).sqrt()).clamp(-CLIP, CLIP)], 1)
            v = 2 * np.pi * self.c * z.unsqueeze(-1)
            e = torch.cat([torch.sin(v), torch.cos(v)], -1)
            e = torch.relu(torch.einsum("nfk,fkd->nfd", e, self.w) + self.b)
            h = e.flatten(1)
            if "dcn" in arch:
                x0 = h
                for V, U, b in zip(self.V, self.U, self.cb):
                    h = x0 * (h @ V @ U + b) + h
            if "tabm" in arch:
                # (x ⊙ r) W를 x (diag(r) W)로 계산해 member마다 입력을 펼치지 않는다
                lin = self.mlp[0]
                h = torch.einsum("nf,khf->knh", h, lin.weight[None] * self.R[:, None, :]) + lin.bias
                h = self.mlp[1:](h)
                with torch.autocast("cuda", enabled=False):
                    s = (h.float() * self.hw[:, None, :]).sum(-1) + self.hb[:, None]
                # 학습 때는 member별 점수, 평가 때는 member 평균
                return s if self.training else s.mean(0)
            h = self.mlp(h)
            if arch == "set":
                pos = torch.arange(len(seg), device=seg.device) - (cnt.cumsum(0) - cnt)[seg]
                q = self.proj(h)
                dense = q.new_zeros(len(cnt), int(cnt.max()), SET_D).index_put((seg, pos), q)
                pad = torch.arange(dense.shape[1], device=seg.device) >= cnt[:, None]
                a = self.enc(dense, src_key_padding_mask=pad)[seg, pos]
            # bf16은 점수 간격이 커 같은 목록에 동점이 생긴다. 마지막 층은 float32로 계산한다
            with torch.autocast("cuda", enabled=False):
                s = self.head(h.float())
                return (s + self.out(a.float()) if arch == "set" else s).squeeze(-1)

    # 열을 읽는 동안 다른 사용자가 이 GPU를 채우지 않게 학습에 쓸 메모리를 먼저 잡는다
    hold = torch.empty(int(os.environ.get("RESERVE_GB", 12)) << 30, dtype=torch.uint8, device="cuda")
    del hold
    t0 = time.time()
    out = Path(os.environ.get("CACHE", "submissions/cache"))
    ds, stat = [], None
    for k in folds or (SUB if sub else TRAIN):
        ds.append(load(src, k, stat, True, kd, groups))
        stat = ds[0]["stat"]
        print(f"fold{k} 읽음 {len(ds[-1]['u']):,}행, {time.time() - t0:.0f}초", flush=True)
    off = np.cumsum([0] + [len(d["u"]) for d in ds])
    s = np.concatenate([d["s"] + o for d, o in zip(ds, off)])
    e = np.concatenate([d["e"] + o for d, o in zip(ds, off)])
    lab = np.concatenate([d["l"] for d in ds])
    if kd:
        g, n = np.repeat(np.arange(len(s)), e - s), len(s)
        tea = np.concatenate([d["t"] for d in ds]).astype(np.float64)
        nl = {t: -np.log(np.clip(usoftmax(g, tea / t, n)[lab == 1], 1e-12, None)).mean() for t in T_GRID}
        tt = min(nl, key=nl.get)
        tea = usoftmax(g, tea / tt, n).astype(np.float32)
        print(f"GBDT 온도 {tt}, 정답 log loss " + ", ".join(f"{a} {b:.4f}" for a, b in nl.items()), flush=True)
    x = np.concatenate([d.pop("x") for d in ds])
    del ds
    lists = np.arange(len(s))[:int(os.environ.get("LISTS", len(s)))]
    if sub:
        f0 = load(src, target, stat, groups=groups)
        if not target:
            ub = np.load("submissions/cache/member_cand0_ub.npz")
            assert (ub["u"] == f0["u"]).all() and (ub["book"] == f0["book"]).all()  # 블렌드가 이 행 순서로 예측을 읽는다
        # 학습 표준화 기준으로 잰 test 열 평균이 가장 많이 옮겨 간 열
        feats = list(dict.fromkeys(f for g in groups for f in GROUPS[g]))
        mv = np.array([np.nan_to_num(np.nanmean(f0["x"][:, j], dtype=np.float64)) for j in range(len(feats))])
        print("test 표준화 평균이 큰 열: " + ", ".join(f"{feats[j]} {mv[j]:+.2f}" for j in np.argsort(-np.abs(mv))[:10]), flush=True)
        print(f"열 {x.shape[1]}개, 학습 목록 {len(lists):,}개, test {len(f0['u']):,}행, {time.time() - t0:.0f}초", flush=True)
    else:
        f2, f1 = load(src, 2, stat, groups=groups), load(src, 1, stat, groups=groups)
        n2 = len(np.load(src / "y2.npz")["users"])
        print(f"열 {x.shape[1]}개, 학습 목록 {len(lists):,}개, fold2 {len(f2['u']):,}행, fold1 {len(f1['u']):,}행, {time.time() - t0:.0f}초", flush=True)

    class Lists(torch.utils.data.Dataset):
        """사용자 BATCH명의 후보 행을 한 줄로 이어 붙인 묶음"""

        def __init__(self, order):
            self.order = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]

        def __len__(self):
            return len(self.order)

        def __getitem__(self, i):
            us = self.order[i]
            idx = np.concatenate([np.arange(s[q], e[q]) for q in us])
            seg = np.repeat(np.arange(len(us)), e[us] - s[us])
            q = torch.from_numpy(tea[idx]) if kd else torch.zeros(0)
            return torch.from_numpy(x[idx]), torch.from_numpy(seg), torch.from_numpy(np.flatnonzero(lab[idx] == 1)), q

    def batches(ds):
        """묶음을 thread로 미리 만든다. 공유 메모리(/dev/shm)를 쓰지 않는다"""
        with ThreadPoolExecutor(4) as ex:
            q = deque()
            for i in range(len(ds)):
                q.append(ex.submit(lambda i: [t.pin_memory() for t in ds[i]], i))
                if len(q) == 8:
                    yield q.popleft().result()
            while q:
                yield q.popleft().result()

    def unperm(d, p):
        """새 행을 붙여 정렬한 표의 예측을 기존 행 다음 새 행 순서로 되돌린다"""
        if d["perm"] is None:
            return p
        q = np.empty_like(p)
        q[d["perm"]] = p
        return q

    def predict(net, d, idx=None):
        net.eval()
        idx = np.arange(len(d["u"])) if idx is None else idx
        out, u = [], d["u"][idx]
        # 목록 정보를 쓰는 판은 목록을 자르지 않게 사용자 BATCH명씩 채점한다
        cut = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])[::BATCH] if arch else np.arange(0, len(idx), CHUNK)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for a, b in zip(cut, np.r_[cut[1:], len(idx)]):
                seg = torch.from_numpy(np.cumsum(np.r_[False, u[a + 1:b] != u[a:b - 1]]))
                out.append(net(torch.from_numpy(d["x"][idx[a:b]]).cuda(), seg.cuda()).cpu().numpy())
        return np.concatenate(out)

    def keep_mask(seed):
        """seed마다 열 묶음 GROUP_DROP 비율을 골라, 고른 묶음에만 든 열을 0으로 가리는 표시"""
        drop = set(np.random.default_rng(DROP_SEED + seed).choice(len(groups), round(GROUP_DROP * len(groups)), replace=False).tolist())
        kept = {f for i, g in enumerate(groups) if i not in drop for f in GROUPS[g]}
        feats = list(dict.fromkeys(f for g in groups for f in GROUPS[g]))
        print(f"seed {seed} 가린 묶음: {' '.join(groups[i] for i in sorted(drop))}, 가린 열 {sum(f not in kept for f in feats)}개", flush=True)
        return torch.tensor([f in kept for f in feats], dtype=torch.float32)

    def train(seed, sigma, lam=0.0):
        """epoch마다 가중치 평균(EMA) 모델을 fold2 early stopping 사용자로 재고 가장 높은 epoch의 모델을 돌려준다"""
        if not sub:
            # BASE의 early stopping 사용자는 seed 셋뿐이라 seed 3부터 돌려쓴다
            es = np.load(src / f"fold2_{BASE}{SEEDS[seed % len(SEEDS)]}_es.npy")
            er = np.flatnonzero(np.isin(f2["u"], es))
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = PLR(sigma).cuda()
        if "drop" in arch:
            net.mask.copy_(keep_mask(seed))
        ema = copy.deepcopy(net)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(Lists(lists)), pct_start=WARM)
        best, t = (-1.0, 0, None), 0
        for ep in range(1, EPOCHS + 1):
            t1, losses = time.time(), []
            net.train()
            for bx, seg, pos, q in batches(Lists(rng.permutation(lists))):
                bx, seg, pos = bx.cuda(non_blocking=True), seg.cuda(non_blocking=True), pos.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = net(bx, seg)
                # 목록 softmax CE. 목록마다 최댓값을 빼고 logsumexp를 낸다. TabM은 member별 CE의 평균이다
                loss = 0
                for pk in (p if p.dim() == 2 else p[None]):
                    m = torch.full((len(pos),), -torch.inf, device="cuda").scatter_reduce(0, seg, pk.detach(), "amax")
                    lse = m + torch.zeros(len(pos), device="cuda").index_add(0, seg, (pk - m[seg]).exp()).log()
                    loss = loss + (lse - pk[pos]).mean() / (len(p) if p.dim() == 2 else 1)
                if lam:
                    # GBDT 목록 분포와의 cross entropy. 정답 확률 1이 λ 비율로 GBDT 분포로 바뀐다
                    loss = (1 - lam) * loss + lam * (lse.mean() - (q.cuda(non_blocking=True) * p).sum() / len(pos))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                t += 1
                w = min(EMA, (1 + t) / (EMA_WARM + t))
                with torch.no_grad():
                    for a, b in zip(ema.parameters(), net.parameters()):
                        a.lerp_(b, 1 - w)
                losses.append(loss.item())
            if sub:
                print(f"seed {seed} epoch {ep}: loss {np.mean(losses):.4f}, {time.time() - t1:.0f}초", flush=True)
                if ep == min(SUB_EPOCH, EPOCHS):
                    return ema
                continue
            v = metrics(pos_rank(f2["u"][er], f2["l"][er], predict(ema, f2, er), n2))["ndcg"][es].mean()
            print(f"seed {seed} σ {sigma:.4g} epoch {ep}: loss {np.mean(losses):.4f}, fold2 early stopping NDCG@20 {v:.5f}, {time.time() - t1:.0f}초", flush=True)
            if v > best[0]:
                best = (v, ep, copy.deepcopy(ema))
        print(f"seed {seed} σ {sigma:.4g}: best epoch {best[1]}, {best[0]:.5f}, 최대 GPU 메모리 {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB", flush=True)
        return best

    def save(seed, net):
        tag = ("plrkd" if kd else "plr" + arch + "wide" * wide) + (f"_s{seed}" if seed else "")
        for k, d in ((1, f1), (2, f2)):
            np.save(src / f"fold{k}_{tag}_pred.npy", unperm(d, predict(net, d)).astype(np.float32))
        np.save(src / f"fold2_{tag}_es.npy", np.load(src / f"fold2_{BASE}{SEEDS[seed % len(SEEDS)]}_es.npy"))
        print(f"{tag} 예측 저장, {time.time() - t0:.0f}초", flush=True)

    if sub:
        for seed in sub:
            tag = "plr" + (f"_s{seed}" if seed else "")
            net = train(seed, SUB_SIGMA)
            if not target:
                torch.save(net.state_dict(), out / f"member_{tag}_net.pt")
            p = predict(net, f0)
            assert np.isfinite(p).all()
            if target:
                name = "plr" + "".join(map(str, folds)) + (f"_s{seed}" if seed else "")
                np.save(src / f"fold{target}_{name}_pred.npy", p.astype(np.float32))
                print(f"{name} fold{target} 예측 저장 {len(p):,}행, {time.time() - t0:.0f}초", flush=True)
                continue
            np.save(out / f"member_{tag}_test.npy", p.astype(np.float64))
            print(f"{tag} test 예측 저장 {len(p):,}행, {time.time() - t0:.0f}초", flush=True)
        return

    if arch or wide or seeds != range(3):
        for seed in seeds:
            save(seed, train(seed, SUB_SIGMA)[2])
        return

    if kd:
        res = {}
        for lam in LAMS:
            print(f"증류 비율 λ {lam}", flush=True)
            res[lam] = train(0, SIGMA, lam)
        b = max(res, key=lambda q: res[q][0])
        print(f"고른 λ {b}: " + ", ".join(f"{q} {r[0]:.5f}" for q, r in res.items()), flush=True)
        save(0, res[b][2])
        for seed in (1, 2):
            save(seed, train(seed, SIGMA, b)[2])
        return

    res, todo = {}, list(SIGMAS)
    while todo:
        for sg in todo:
            res[sg] = train(0, sg)
        b = max(res, key=lambda q: res[q][0])
        # 끝값이 골라지면 그쪽으로 3배 넓힌다
        todo = [b / 3 if b == min(res) else b * 3] if b in (min(res), max(res)) and len(res) < MAX_SIGMA else []
    print(f"고른 σ {b:.4g}: " + ", ".join(f"{q:.4g} {r[0]:.5f}" for q, r in sorted(res.items())), flush=True)
    save(0, res[b][2])
    for seed in (1, 2):
        save(seed, train(seed, b)[2])


def judge(src):
    """신경망 두 판(plr, plrkd)의 seed 평균을 BASE seed 평균과 같은 변환으로 섞고, fold2 A에서 고른 판, 변환, 가중을 fold1과 fold2 B에서 잰다"""
    nets = ("plr", "plrkd", "both")
    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{m}{s}_es.npy") for m in (*nets[:2], BASE) for s in SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in split2(src, n[2]))
    u, l, avg = {}, {}, {}
    for k in (1, 2):
        u[k], l[k] = rows(k)
        for m in (*nets[:2], BASE):
            p = [np.load(src / f"fold{k}_{m}{s}_pred.npy") for s in SEEDS]
            assert all(len(q) == len(u[k]) for q in p)
            avg["rank", k, m] = sum(user_rank(u[k], q) for q in p) / len(p)
            avg["z", k, m] = sum(user_z(u[k], q, n[k]) for q in p) / len(p)
        for kind in ("rank", "z"):
            avg[kind, k, "both"] = (avg[kind, k, "plr"] + avg[kind, k, "plrkd"]) / 2

    def ev(kind, k, m, w):
        return metrics(pos_rank(u[k], l[k], w * avg[kind, k, m] + (1 - w) * avg[kind, k, BASE], n[k]))

    a = {(kind, m, i): ev(kind, 2, m, i / 10)["ndcg"][a_users].mean() for kind in ("rank", "z") for m in nets for i in range(10 + 1)}
    for kind in ("rank", "z"):
        for m in nets:
            print(f"{kind} {m} fold2 A: " + ", ".join(f"{i / 10:.1f} {a[kind, m, i]:.5f}" for i in range(10 + 1)), flush=True)
    best = max(a, key=a.get)
    rep = {"kind": best[0], "net": best[1], "w": best[2] / 10}
    sel = {"판정": best}
    for m in nets:
        for kind in ("rank", "z"):
            sel[f"{m} {kind} 단독"] = (kind, m, 10)
    for key, (kind, m, i) in sel.items():
        f1 = cmp([ev(kind, 1, m, i / 10)], [ev(kind, 1, m, 0)])
        f2 = cmp([ev(kind, 2, m, i / 10)], [ev(kind, 2, m, 0)], b_users)
        rep[key] = {"fold1": f1, "fold2_b": f2}
        print(f"J {key} {kind} {m} 가중 {i / 10:.1f}: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
              f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}, fold1 recall@20 {f1['recall']['mean']:+.5f}", flush=True)
    for m in nets:
        r = [ev("rank", 1, m, i)["ndcg"] for i in (0, 1)]
        print(f"fold1 NDCG@20 {BASE} {r[0].mean():.4f}, {m} {r[1].mean():.4f}, 사용자별 상관 {np.corrcoef(r)[0, 1]:.4f}", flush=True)
    Path("results/plrnn").mkdir(exist_ok=True)
    json.dump(rep, open("results/plrnn/judge.json", "w"), ensure_ascii=False, indent=1)


def judge2(src):
    """새 판이 든 신경망 평균(한 판이나 두 판)마다 BASE와 섞는 가중을 움직여 fold2 A에서 하나를 고르고, 신경망 수를 맞춘 plr 0.5 완성본과 fold1, fold2 B에서 짝짓는다"""
    ms = ("plr", *sys.argv[3].split(","))
    nets = [c for r in (1, 2) for c in combinations(ms, r) if c != ("plr",)]
    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{BASE}{s}_es.npy") for s in SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in split2(src, n[2]))
    u, l, z = {}, {}, {}
    for k in (1, 2):
        u[k], l[k] = rows(k)
        for m in (*ms, BASE):
            z[k, m] = sum(user_z(u[k], np.load(src / f"fold{k}_{m}{s}_pred.npy"), n[k]) for s in SEEDS) / len(SEEDS)
        z[k, "plr3"] = sum(user_z(u[k], np.load(src / f"fold{k}_plr_s{s}_pred.npy"), n[k]) for s in (3, 4, 5)) / 3

    def ev(k, c, w):
        return metrics(pos_rank(u[k], l[k], w * sum(z[k, m] for m in c) / len(c) + (1 - w) * z[k, BASE], n[k]))

    a = {(c, i): ev(2, c, i / 10)["ndcg"][a_users].mean() for c in nets for i in range(10 + 1)}
    for c in nets:
        print(f"{'+'.join(c)} fold2 A: " + ", ".join(f"{i / 10:.1f} {a[c, i]:.5f}" for i in range(10 + 1)), flush=True)
    c, i = max(a, key=a.get)
    ref = {(r, k): ev(k, ("plr", "plr3")[:r], 0.5) for r in (1, 2) for k in (1, 2)}
    rep = {"net": c, "w": i / 10}
    for key, (q, w) in {"판정": (c, i / 10), **{f"{m} 단독": ((m,), 1.0) for m in ms}}.items():
        f1, f2 = cmp([ev(1, q, w)], [ref[len(q), 1]]), cmp([ev(2, q, w)], [ref[len(q), 2]], b_users)
        rep[key] = {"fold1": f1, "fold2_b": f2}
        print(f"J2 {key} {'+'.join(q)} 가중 {w:.1f}, 신경망 {3 * len(q)}개 plr 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
              f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}, fold1 recall@20 {f1['recall']['mean']:+.5f}", flush=True)
    json.dump(rep, open(f"results/plrnn/{sys.argv[4]}.json", "w"), ensure_ascii=False, indent=1)


def judgef(src):
    """학습 fold 2, 3, 4, 6 신경망과 2, 3, 4 신경망을 BASE와 0.5씩 섞은 완성본의 fold1 차이"""
    n = len(np.load(src / "y1.npz")["users"])
    u, l = rows(1)

    def z(m):
        return sum(user_z(u, np.load(src / f"fold1_{m}{s}_pred.npy"), n) for s in SEEDS) / len(SEEDS)

    b = z(BASE)
    m = {k: metrics(pos_rank(u, l, 0.5 * z(k) + 0.5 * b, n)) for k in ("plr2346", "plr234", "plr")}
    rep = {}
    for a, c in (("plr2346", "plr234"), ("plr2346", "plr"), ("plr234", "plr")):
        rep[f"{a}-{c}"] = r = cmp([m[a]], [m[c]])
        print(f"JF {a} - {c}: fold1 {r['ndcg']['mean']:+.5f} se {r['ndcg']['se'][0]:.5f}, recall@20 {r['recall']['mean']:+.5f}", flush=True)
    json.dump(rep, open("results/plrnn/judgef.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"fit": fit, "fitkd": lambda q: fit(q, True), "judge": judge, "judge2": judge2,
     "judgef": judgef, "fitmore": lambda q: fit(q, seeds=(3, 4, 5)), "fitwide": lambda q: fit(q, wide=True),
     "fitfold": lambda q: fit(q, sub=(0, 1, 2), folds=tuple(map(int, sys.argv[3])), target=1),
     "fitset": lambda q: fit(q, arch="set"), "fitrel": lambda q: fit(q, arch="rel"),
     "sub": lambda q: fit(q, sub=[int(i) for i in sys.argv[3].split(",")])}[sys.argv[1]](Path(sys.argv[2]))
