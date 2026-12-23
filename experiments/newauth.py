"""새 저자 전용 SASRec. A2 SASRec(p14_a2)과 같은 구조와 데이터로 학습하되, 다음 책의 첫 저자가
그때까지 입력에 없던 위치만 loss에 넣고 softmax 분모에서 이력 저자의 책을 뺀다. 후보마다 낸 점수를 PLR 신경망 입력 열로 더한다.

서버: FOLDS=136 CUDA_VISIBLE_DEVICES=N python -u -m experiments.newauth sasrec results/newauth/rr
      (seed 0-2 확률 평균의 log와 사용자 안 순위를 cand{k}_side_newauth.pkl에 쓴다. 이력 저자의 후보는 결측이고 fold0은 제출용이다)
      CUDA_VISIBLE_DEVICES=N python -u -m experiments.newauth fit results/newauth/rr
      (두 열을 더한 PLR 신경망 plrna를 seed 0-2로 학습한다. 판정은 experiments.plrnn judge2 results/newauth/rr plrna judge_na)
results/newauth/rr은 results/rerank3의 후보 표와 예측을 링크한 폴더다.
NA_N, NA_EPOCHS는 표본 실행에서 사용자 수와 epoch 수를 줄인다.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.rerank import GROUPS, read_cand
from src.data import load_books, load_interactions
from src.features import first_author
from src.split import leave_last_out

COLS = ["na_lp", "na_rank"]
SEEDS = range(3)


def patch(auth):
    """src.sasrec의 loss와 예측을 새 저자 판으로 바꾸고 fit_predict를 돌려준다. auth는 모델 안 책 번호(0은 padding) 순서의 저자 번호다.
    이력이 길어 나눈 학습 행은 행 앞에서 읽은 저자까지 본 저자로 센다"""
    import torch
    import torch.nn.functional as F

    from src import sasrec as S
    predict, logprob, memo = S._predict, S._cand_logprob, {}
    rows, pad, prior, batch = S._rows, S._pad_left, {}, []
    order = np.argsort(auth, kind="stable")
    ptr = np.searchsorted(auth[order], np.arange(auth.max() + 2))

    def rows_prior(train, L, sample, rng):
        """학습 행마다 행 시작 앞의 이력 저자를 적어 둔다. 행은 이력 배열의 view다"""
        out, ids = rows(train, L, sample, rng)
        prior.clear()
        for q, i in zip(out, ids):
            st = (q.ctypes.data - train[i].ctypes.data) // q.itemsize
            if st:
                prior[id(q)] = np.unique(auth[train[i][:st]])
        return out, ids

    def pad_prior(seqs, n):
        batch[:] = [prior.get(id(q)) for q in seqs]
        return pad(seqs, n)

    def loss(model, x, y, *_):
        a = torch.as_tensor(auth, device=x.device)
        ax, L = a[x], x.size(1)
        past = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        before = torch.zeros(len(x), int(auth.max()) + 1, dtype=torch.bool, device=x.device)
        for j, q in enumerate(batch[:len(x)]):
            if q is not None:
                before[j, torch.as_tensor(q, device=x.device)] = True
        del batch[:len(x)]
        old = ((ax[:, None, :] == a[y][:, :, None]) & past).any(2) | before.gather(1, a[y])
        b, p = ((y > 0) & ~old).nonzero(as_tuple=True)
        seen = torch.zeros(len(b), int(auth.max()) + 1, dtype=torch.bool, device=x.device)
        seen.scatter_(1, ax[b].masked_fill(~past[p], 0), True)
        seen |= before[b]
        seen[:, 0] = True
        logit = model.encode(x)[b, p] @ model.out_weight().T
        return F.cross_entropy(logit.masked_fill(seen[:, a], -torch.inf), y[b, p])

    def block(seen):
        """사용자마다 본 책과 이력 저자의 모든 책"""
        if id(seen) not in memo:
            memo[id(seen)] = [np.concatenate([s, *(order[ptr[q]:ptr[q + 1]] for q in np.unique(auth[s]))]) for s in seen]
        return memo[id(seen)]

    def run(*a, **k):
        memo.clear()  # 지난 학습의 목록과 id가 겹치지 않게 비운다
        return S.fit_predict(*a, **k)

    S._loss, S._rows, S._pad_left = loss, rows_prior, pad_prior
    S._predict = lambda m, seqs, seen, *a, **k: predict(m, seqs, block(seen), *a, **k)
    S._cand_logprob = lambda m, seqs, seen, *a, **k: logprob(m, seqs, block(seen), *a, **k)
    return run


def sasrec(out):
    import torch

    from experiments.sasrec_tune import CONFIGS, model_args
    from src.seed import seed_everything

    auth = np.r_[0, pd.factorize(load_books()["author"].map(first_author))[0] + 1]
    assert (auth[1:] > 0).all()
    fit_predict = patch(auth)
    df = load_interactions()
    for k in map(int, os.environ["FOLDS"]):
        f = out / f"cand{k}_side_newauth.pkl"
        if f.exists():
            continue
        hist = leave_last_out(df, k)[0] if k else df
        users = np.load(out / f"y{k}.npz")["users"]
        c = read_cand(out, k, ["u", "book", "label"])
        if os.environ.get("NA_N"):
            users = users[:int(os.environ["NA_N"])]
            c = c[c.u < len(users)]
        cu = c.u.to_numpy()
        assert (cu[1:] >= cu[:-1]).all()
        cand = np.split(c.book.to_numpy(), np.searchsorted(cu, np.arange(1, len(users))))
        kw = model_args(CONFIGS["p14_a2"])
        if os.environ.get("NA_EPOCHS"):
            kw["max_epochs"] = int(os.environ["NA_EPOCHS"])
        print(f"[fold{k}] 사용자 {len(users)}, 후보 {len(c)}", flush=True)
        p = np.zeros(len(c))
        for seed in SEEDS:
            seed_everything(seed)
            _, val, lp = fit_predict(hist, users, scores=True, cand=cand, device="cuda" if torch.cuda.is_available() else "cpu",
                                     log=lambda m: print(" ", m, flush=True), **kw)
            p += np.exp(np.concatenate(lp).astype(np.float64)) / len(SEEDS)
            print(f"  fold{k} seed {seed} best val {val:.4f}", flush=True)
        sd = c[["u", "book"]].copy()
        sd["na_lp"] = np.log(np.where(p > 0, p, np.nan)).astype(np.float32)
        sd["na_rank"] = sd.groupby("u").na_lp.rank(ascending=False, method="first").astype(np.float32)
        sd.to_pickle(f)
        print(f"fold{k} 새 저자 열 끝, 이력 저자 후보(결측) {sd.na_lp.isna().mean():.4f}", flush=True)
        if k:
            # 정답이 새 저자 책이고 후보에 있는 사용자에서, 새 저자 후보끼리의 정답 순위를 A2 점수와 견준다
            new = sd.na_lp.notna()
            a2 = sum(np.exp(np.load(f"results/sasrec_tune/a2full{k}{s}.npz")["lp"][:len(sd)].astype(np.float64)) for s in ("", "_s1", "_s2"))
            r = pd.DataFrame({"A2": pd.Series(a2, sd.index).where(new).groupby(sd.u).rank(ascending=False, method="first"),
                              "새 저자": sd.na_rank})[(c.label == 1) & new]
            nd = (1 / np.log2(r + 1)).where(r <= 20, 0).mean()
            print(f"  새 저자 정답 {len(r)}명, 새 저자 후보 안 NDCG@20: " + ", ".join(f"{n} {v:.4f}" for n, v in nd.items()), flush=True)


def fit(out):
    from experiments import plrnn
    GROUPS["newauth"] = COLS
    plrnn.FEAT_GROUPS = [*plrnn.FEAT_GROUPS, "newauth"]
    plrnn.fit(out, arch="na")


if __name__ == "__main__":
    {"sasrec": sasrec, "fit": fit}[sys.argv[1]](Path(sys.argv[2]))
