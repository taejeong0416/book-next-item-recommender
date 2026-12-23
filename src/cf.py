"""순서를 쓰지 않는 item-item CF(RP3beta, ItemKNN, EASE)와 끝에서 20권 1/j 가중 사용자 점수."""
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from .features import reverse_tie_blocks, user_seqs

N_ITEMS = 46629


def binary(hist):
    u = hist["user_id"].to_numpy()
    _, ui = np.unique(u, return_inverse=True)
    X = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (ui, hist["book_id"].to_numpy())),
                      shape=(ui.max() + 1, N_ITEMS))
    X.data[:] = 1.0
    return X


def rp3beta(hist, alpha=1.0, beta=0.6, top_k=100, block=2000):
    X = binary(hist)
    # alpha 0은 0 아닌 칸만 1로 둔다(scipy 희소 행렬 power(0)은 오류)
    P_ui = normalize(X, norm="l1", axis=1)
    P_iu = normalize(X.T.tocsr(), norm="l1", axis=1)
    P_ui, P_iu = (P_ui.power(alpha), P_iu.power(alpha)) if alpha else (P_ui.sign(), P_iu.sign())
    pop = np.asarray(X.sum(0)).ravel()
    inv = np.where(pop > 0, np.power(np.maximum(pop, 1), -beta), 0.0).astype(np.float32)
    rows, cols, vals = [], [], []
    for s in range(0, N_ITEMS, block):
        W = (P_iu[s:s + block] @ P_ui).toarray() * inv
        e = min(s + block, N_ITEMS)
        W[np.arange(e - s), np.arange(s, e)] = 0
        idx = np.argpartition(-W, top_k, axis=1)[:, :top_k]
        v = np.take_along_axis(W, idx, 1)
        v = v / np.maximum(v.sum(1, keepdims=True), 1e-12)
        rows.append(np.repeat(np.arange(s, e), top_k)); cols.append(idx.ravel()); vals.append(v.ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N_ITEMS, N_ITEMS))


def itemknn(hist, shrink=10.0, top_k=100, block=2000):
    X = binary(hist)
    Xt = X.T.tocsr()
    norm = np.sqrt(np.asarray(X.sum(0)).ravel()).astype(np.float32)
    rows, cols, vals = [], [], []
    for s in range(0, N_ITEMS, block):
        e = min(s + block, N_ITEMS)
        W = (Xt[s:e] @ X).toarray() / (np.outer(norm[s:e], norm) + shrink + 1e-9)
        W[np.arange(e - s), np.arange(s, e)] = 0
        idx = np.argpartition(-W, top_k, axis=1)[:, :top_k]
        rows.append(np.repeat(np.arange(s, e), top_k)); cols.append(idx.ravel())
        vals.append(np.take_along_axis(W, idx, 1).ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N_ITEMS, N_ITEMS))


def ease(hist, lam):
    X = binary(hist)
    G = (X.T @ X).toarray().astype(np.float32)
    G[np.diag_indices_from(G)] += lam
    P = scipy.linalg.inv(G, overwrite_a=True, check_finite=False)
    B = -P / np.diag(P)
    B[np.diag_indices_from(B)] = 0
    return B


def user_vec(hist, users):
    """users 순서의 끝에서 20권 1/j 가중 사용자 벡터(sparse)."""
    real = user_seqs(reverse_tie_blocks(hist))
    r_, c_, v_ = [], [], []
    for i, u in enumerate(users):
        items = real[u][-20:][::-1]
        r_.append(np.full(len(items), i)); c_.append(items); v_.append(1 / np.arange(1, len(items) + 1))
    return sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(len(users), N_ITEMS))


def user_top(hist, users, W, top=100, block=2000):
    """끝에서 20권 1/j 가중 사용자 벡터 x W에서 본 책을 뺀 상위 top개 후보와 점수."""
    seen = hist.groupby("user_id")["book_id"].agg(lambda s: np.unique(s.to_numpy()))
    Xu = user_vec(hist, users)
    top_b = np.full((len(users), top), -1, dtype=np.int64)
    top_s = np.zeros((len(users), top), dtype=np.float32)
    for s in range(0, len(users), block):
        D = Xu[s:s + block] @ W
        D = D.toarray() if sp.issparse(D) else np.array(D)
        for i, u in enumerate(users[s:s + block]):
            D[i, seen[u]] = 0
        idx = np.argpartition(-D, top, axis=1)[:, :top]
        v = np.take_along_axis(D, idx, 1)
        o = np.argsort(-v, axis=1, kind="stable")
        idx, v = np.take_along_axis(idx, o, 1), np.take_along_axis(v, o, 1)
        top_b[s:s + block] = np.where(v > 0, idx, -1)
        top_s[s:s + block] = np.where(v > 0, v, 0)
    return top_b, top_s
