"""transition과 SASRec 점수 blend."""
import numpy as np


def blend(tb, ts, sb, sl, w, bs=4096):
    """transition 후보(tb, 점수 ts, 빈 칸 -1)와 SASRec 후보(sb, logit sl)를 섞은 상위 20개.

    transition 점수는 사용자별 합이 1이 되게 나누고 SASRec은 top-k logit의 softmax를 써서 (1-w) x transition + w x SASRec으로 정렬한다.
    """
    out = []
    for s in range(0, len(tb), bs):
        t_b, t_s, s_b, s_l = tb[s:s + bs], ts[s:s + bs].astype(np.float64), sb[s:s + bs], sl[s:s + bs].astype(np.float64)
        t_p = t_s / np.maximum(t_s.sum(1, keepdims=True), 1e-12)
        s_p = np.exp(s_l - s_l.max(1, keepdims=True))
        s_p /= s_p.sum(1, keepdims=True)
        eq = s_b[:, :, None] == t_b[:, None, :]
        sas = w * s_p + (1 - w) * (eq * t_p[:, None, :]).sum(2)
        tr = np.where(eq.any(1) | (t_b < 0), -np.inf, (1 - w) * t_p)
        cand_b, cand_s = np.concatenate([s_b, t_b], 1), np.concatenate([sas, tr], 1)
        idx = np.argsort(-cand_s, axis=1, kind="stable")[:, :20]
        out.append(np.take_along_axis(cand_b, idx, 1))
    return np.concatenate(out)


def blend_many(books, probs, weights, bs=1024):
    """모델별 후보(books[m], 빈 칸 -1)와 사용자 안에서 정규화한 점수(probs[m])를 weights로 더한 상위 20개."""
    out = []
    for s in range(0, len(books[0]), bs):
        bl = [b[s:s + bs] for b in books]
        cand = np.concatenate(bl, 1)
        score = np.zeros(cand.shape, dtype=np.float64)
        for b, p, w in zip(bl, probs, weights):
            if w:
                score += w * ((cand[:, :, None] == b[:, None, :]) * p[s:s + bs][:, None, :]).sum(2)
        eq = cand[:, :, None] == cand[:, None, :]
        dup = np.triu(np.ones(eq.shape[1:], dtype=bool), 1)[None] & eq
        score[dup.any(1) | (cand < 0)] = -np.inf
        idx = np.argsort(-score, axis=1, kind="stable")[:, :20]
        out.append(np.take_along_axis(cand, idx, 1))
    return np.concatenate(out)


def sum_norm(s):
    s = s.astype(np.float64)
    return s / np.maximum(s.sum(1, keepdims=True), 1e-12)


def softmax(l):
    p = np.exp(l.astype(np.float64) - l.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)
