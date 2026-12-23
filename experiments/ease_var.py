"""EASE 정규화 변형(EDLAE, DAN)과 사용자 벡터 변형.

DAN 공식 코드(https://github.com/psm1206/DAN code/model.py EASE_DAN)를 따른다.
G = Xᵀ D_U^-β X, 대각에 λ + p/(1-p) x 아이템 빈도를 더해 P = G^-1, B = I - P / diag(P),
W_ij = B_ij x (d_i / d_j)^α, 대각 0. p = α = β = 0이면 EASE, α = β = 0이면 EDLAE다.
아이템 빈도 d는 0이면 1로 둔다(공식 코드는 0을 다루지 않는다).
값은 reranker 학습, early stopping, 보고에 쓰지 않는 fold5의 단독 NDCG@20으로 고른다.
1단계는 α = β = 0에서 λ와 p 격자, 2단계는 그 최고점에서 α와 β 격자이고, 최고점의 사용자 벡터 변형을 함께 잰다.
서버 GPU: CUDA_VISIBLE_DEVICES=N python -u -m experiments.ease_var repro results/ease_var  (지금 EASE 재현)
         CUDA_VISIBLE_DEVICES=N python -u -m experiments.ease_var tune results/ease_var
         CUDA_VISIBLE_DEVICES=N python -u -m experiments.ease_var out results/ease_var   (best.json 설정의 fold1 상위 100개)
         CUDA_VISIBLE_DEVICES=N FOLDS=12346 python -u -m experiments.ease_var full results/rerank3   (후보 전체 원점수)
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

# 46,629권 dense 행렬을 여러 번 잡고 놓아 단편화를 막는다
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

from src.cf import N_ITEMS
from src.data import load_interactions, load_user_ids
from src.features import reverse_tie_blocks, user_seqs
from src.metrics import evaluate
from src.split import leave_last_out

# 격자. λ 100과 p 0은 기본 EASE이고, 나머지는 DAN 공식 스크립트의 데이터셋별 값(λ 10-50, p 0.2-0.7, α와 β 0.2-0.3)을 둘러싼다
LAMS = (10, 20, 50, 100, 200)
PS = (0.0, 0.2, 0.4, 0.6, 0.8)
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4)
BETAS = (0.0, 0.1, 0.2, 0.3, 0.4)
# 사용자 벡터: 끝 20권 1/j(지금 EASE), 끝 5권 1/j, 전체 이력 1(공식 코드의 입력)
VECS = ("last20", "last5", "all")
TOP = 100
dev = torch.device("cuda")


class Data:
    def __init__(self, k):
        df = load_interactions()
        hist, target = leave_last_out(df, k)
        self.real = user_seqs(reverse_tie_blocks(hist))
        if k == 0:
            # fold0(제출)은 정답이 없어 제출 사용자 순서를 쓴다
            self.users, self.y = load_user_ids(), np.full(len(load_user_ids()), -1)
        else:
            users = target.index.to_numpy()
            self.users = users[np.isin(users, list(self.real))]  # 입력 이력이 없는 사용자 제외
            self.y = target.reindex(self.users).to_numpy()
        u = hist.user_id.to_numpy()
        _, ui = np.unique(u, return_inverse=True)
        pairs = np.unique(np.c_[ui, hist.book_id.to_numpy()], axis=0)
        self.ui, self.bi = torch.tensor(pairs[:, 0], device=dev), torch.tensor(pairs[:, 1], device=dev)
        self.n_u = int(ui.max()) + 1
        self.d_u = torch.bincount(self.ui, minlength=self.n_u).float()
        self.d_i = torch.bincount(self.bi, minlength=N_ITEMS).float()
        self.cache = {}

    def gram(self, beta):
        X = torch.zeros(self.n_u, N_ITEMS, device=dev)
        X[self.ui, self.bi] = 1.0
        X *= self.d_u.pow(-beta / 2)[:, None]
        G = X.T @ X
        del X
        return G

    def vec(self, kind, s, e):
        """사용자 s:e의 입력 벡터(dense)와 본 책 위치."""
        if kind not in self.cache:
            r, c, v = [], [], []
            for i, u in enumerate(self.users):
                seq = self.real[u]
                items = np.unique(seq) if kind == "all" else seq[-(20 if kind == "last20" else 5):][::-1]
                r.append(np.full(len(items), i)); c.append(items)
                v.append(np.ones(len(items)) if kind == "all" else 1 / np.arange(1, len(items) + 1))
            self.cache[kind] = [np.concatenate(z) for z in (r, c, v)]
        if "seen" not in self.cache:
            self.cache["seen"] = [np.concatenate(z) for z in zip(*[(np.full(len(self.real[u]), i), self.real[u])
                                                                    for i, u in enumerate(self.users)])]
        x = torch.zeros(e - s, N_ITEMS, device=dev)
        r, c, v = self.cache[kind]
        m = (r >= s) & (r < e)
        x.index_put_((torch.tensor(r[m] - s, device=dev), torch.tensor(c[m], device=dev)),
                     torch.tensor(v[m], dtype=torch.float32, device=dev), accumulate=True)
        seen = torch.zeros(e - s, N_ITEMS, dtype=torch.bool, device=dev)
        r, c = self.cache["seen"]
        m = (r >= s) & (r < e)
        seen[torch.tensor(r[m] - s, device=dev), torch.tensor(c[m], device=dev)] = True
        return x, seen


def solve(data, lam, p, beta):
    """B = I - P / diag(P), 대각 0(α 변환은 점수에서 한다)."""
    G = data.gram(beta)
    G.diagonal().add_(lam + p / (1 - p) * data.d_i)
    L = torch.linalg.cholesky(G)
    del G
    torch.cuda.empty_cache()
    # cholesky_inverse와 cholesky_solve는 L을 한 벌 더 잡아 GPU 24GB를 넘으므로, 열 묶음마다 풀어 B로 바꾼 뒤 CPU에 모은다
    B = torch.empty(N_ITEMS, N_ITEMS)
    for s in range(0, N_ITEMS, 4096):
        e = min(s + 4096, N_ITEMS)
        eye = torch.zeros(N_ITEMS, e - s, device=dev)
        eye[torch.arange(s, e, device=dev), torch.arange(e - s, device=dev)] = 1.0
        P = torch.cholesky_solve(eye, L)
        P /= -P[torch.arange(s, e, device=dev), torch.arange(e - s, device=dev)]
        P[torch.arange(s, e, device=dev), torch.arange(e - s, device=dev)] = 0.0
        B[:, s:e] = P.cpu()
    del L, eye, P
    torch.cuda.empty_cache()
    return B.to(dev)


def score(data, B, alpha, kind, bs=2048):
    """(x ⊙ d^α) B ⊙ d^-α에서 본 책을 뺀 상위 TOP개."""
    d = data.d_i.clamp(min=1)
    books = np.full((len(data.users), TOP), -1, np.int64)
    scores = np.zeros((len(data.users), TOP), np.float32)
    for s in range(0, len(data.users), bs):
        e = min(s + bs, len(data.users))
        x, seen = data.vec(kind, s, e)
        sc = ((x * d.pow(alpha)) @ B) * d.pow(-alpha)
        sc[seen] = -torch.inf
        v, idx = sc.topk(TOP, dim=1)
        v, idx = v.cpu().numpy(), idx.cpu().numpy()
        # 점수 0 이하는 빈 칸(src/cf.py user_top과 같다)
        books[s:e], scores[s:e] = np.where(v > 0, idx, -1), np.where(v > 0, v, 0)
    return books, scores


def ndcg(data, books):
    return evaluate(books[:, :20], data.y)["ndcg20"]


def tune(out):
    out.mkdir(parents=True, exist_ok=True)
    data = Data(5)
    res = {}

    def run(lam, p, beta, alphas, kinds=("last20",)):
        B = solve(data, lam, p, beta)
        for a, kind in itertools.product(alphas, kinds):
            res[(lam, p, a, beta, kind)] = r = ndcg(data, score(data, B, a, kind)[0])
            print(f"fold5 λ {lam} p {p} α {a} β {beta} {kind}: {r:.4f}", flush=True)
        del B
        torch.cuda.empty_cache()

    for lam, p in itertools.product(LAMS, PS):
        run(lam, p, 0.0, (0.0,))
    lam, p = max(((k[0], k[1]) for k in res), key=lambda q: res[(*q, 0.0, 0.0, "last20")])
    print(f"1단계 최고 λ {lam} p {p}", flush=True)
    for beta in BETAS:
        run(lam, p, beta, ALPHAS)
    best = max(res, key=res.get)
    run(best[0], best[1], best[3], (best[2],), VECS[1:])
    run(100, 0.0, 0.0, (0.0,), VECS[1:])
    print(f"최고 {best}: {res[best]:.4f}, 지금 EASE(λ 100, p 0, last20) {res[(100, 0.0, 0.0, 0.0, 'last20')]:.4f}", flush=True)
    (out / "best.json").write_text(json.dumps(dict(lam=best[0], p=best[1], alpha=best[2], beta=best[3])), encoding="utf-8")
    (out / "tune.json").write_text(json.dumps([[*k, v] for k, v in res.items()]), encoding="utf-8")


def output(out):
    """best.json 설정과 지금 EASE의 사용자 벡터 변형(전체 이력)을 fold별 상위 100개로 저장한다.
    FOLDS(기본 1)와 NAMES(기본 best,ease_all)로 fold와 설정을 고른다."""
    b = json.loads((out / "best.json").read_text(encoding="utf-8"))
    cfg = {"best": (b["lam"], b["p"], b["alpha"], b["beta"], "last20"), "ease_all": (100, 0.0, 0.0, 0.0, "all")}
    for k in map(int, os.environ.get("FOLDS", "1")):
        data = Data(k)
        for name in os.environ.get("NAMES", "best,ease_all").split(","):
            lam, p, alpha, beta, kind = cfg[name]
            B = solve(data, lam, p, beta)
            books, scores = score(data, B, alpha, kind)
            np.savez_compressed(out / f"{name}_top{k}.npz", users=data.users, books=books, scores=scores)
            print(f"fold{k} {name}: {ndcg(data, books):.4f}", flush=True)
            del B
            torch.cuda.empty_cache()


def full(out):
    """후보 전체 EASE 원점수. λ 100, p 0의 B 하나로 전체 이력(all)과 끝 20권 1/j(last20)
    사용자 벡터 점수를 내고, 상위 K로 자르지 않고 out/cand{k}.pkl의 (u, book) 위치에서 원점수를 뽑아 행 순서대로 저장한다."""
    import pandas as pd
    for k in map(int, os.environ.get("FOLDS", "1")):
        c = pd.read_pickle(out / f"cand{k}.pkl")
        u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy().astype(np.int64)
        del c
        data = Data(k)
        # 후보의 u는 y{k}.npz 사용자 위치다
        assert (data.users == np.load(out / f"y{k}.npz")["users"]).all()
        order = np.argsort(u, kind="stable")
        bounds = np.searchsorted(u[order], np.arange(len(data.users) + 1))
        # LAM으로 둘째 λ 열을 따로 낸다(결과 efull{k}_l{LAM}.npz)
        lam = float(os.environ.get("LAM", "100"))
        B = solve(data, lam, 0.0, 0.0)
        res = {kind: np.full(len(u), np.nan, np.float32) for kind in ("all", "last20")}
        bs = int(os.environ.get("BS", "2048"))
        for s in range(0, len(data.users), bs):
            e = min(s + bs, len(data.users))
            rows = order[bounds[s]:bounds[e]]
            ru, rb = torch.tensor(u[rows] - s, device=dev), torch.tensor(b[rows], device=dev)
            for kind in res:
                x, _ = data.vec(kind, s, e)
                res[kind][rows] = (x @ B)[ru, rb].cpu().numpy()
        del B
        torch.cuda.empty_cache()
        np.savez(out / (f"efull{k}.npz" if lam == 100 else f"efull{k}_l{lam:g}.npz"), u=u, book=b, efall=res["all"], eflast=res["last20"])
        print(f"fold{k} efull 끝, 행 {len(u):,}, 결측 all {np.isnan(res['all']).mean():.4f}, "
              f"last20 {np.isnan(res['last20']).mean():.4f}", flush=True)


def repro(out):
    """λ 100, p 0, 끝 20권 1/j가 results/ease/ease100_top1.npz(src/cf.py)와 같은 점수를 내는지 본다."""
    data = Data(1)
    ref = np.load("results/ease/ease100_top1.npz")
    assert (ref["users"] == data.users).all()
    books, _ = score(data, solve(data, 100, 0.0, 0.0), 0.0, "last20")
    same = (books[:, :20] == ref["books"][:, :20]).mean()
    print(f"fold1 GPU EASE {ndcg(data, books):.4f}, CPU EASE {ndcg(data, ref['books']):.4f}, 상위 20개 일치 {same:.4f}", flush=True)


if __name__ == "__main__":
    {"tune": tune, "out": output, "repro": repro, "full": full}[sys.argv[1]](Path(sys.argv[2]))
