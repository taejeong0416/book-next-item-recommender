"""텍스트 임베딩 kNN 측정.

책 텍스트를 "title: ... publisher: ... description: ..."로 Qwen3-Embedding-0.6B에 넣고, item 간 cosine top-100 이웃으로
마지막 책 기준 kNN과 끝에서 20권 1/j 가중 kNN(src/cf.py user_top)을 잰 뒤 세 모델 blend에 더해 본다.
GPU 서버: CUDA_VISIBLE_DEVICES=N python -u -m experiments.text_emb embed results/text_emb
서버 CPU: python -u -m experiments.text_emb knn results/text_emb
         python -u -m experiments.text_emb eval results/text_emb results/blend results/sasrec_tune results/ease [변환:비중 ...]
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.blend import blend_many, softmax, sum_norm
from src.cf import N_ITEMS, user_top
from src.data import load_books, load_interactions
from src.metrics import evaluate, ndcg_per_user, paired
from src.runner import env_folds
from src.split import leave_last_out

MODEL = "Qwen/Qwen3-Embedding-0.6B"


def texts():
    bk = load_books().sort_values("book_id")
    assert (bk["book_id"].to_numpy() == np.arange(N_ITEMS)).all()
    out = []
    for t, p, d in zip(bk["title"], bk["publisher"], bk["description"]):
        parts = [f"{k}: {v}" for k, v in (("title", t), ("publisher", p), ("description", d))
                 if isinstance(v, str) and v.strip()]
        out.append(" ".join(parts))
    return out


def embed(out):
    from sentence_transformers import SentenceTransformer

    out.mkdir(parents=True, exist_ok=True)
    enc = SentenceTransformer(MODEL, model_kwargs={"torch_dtype": "float16"})
    enc.max_seq_length = 512
    tx = texts()
    order = np.argsort([len(t) for t in tx])[::-1]  # 긴 것부터 묶어 padding을 줄인다
    E = enc.encode([tx[i] for i in order], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    emb = np.empty_like(E)
    emb[order] = E
    np.save(out / "qwen06b.npy", emb.astype(np.float16))
    print(f"임베딩 끝 {emb.shape}", flush=True)


def neighbors(emb, top_k=100, block=4096):
    """item 간 cosine top-k 이웃 행렬(자기 자신 제외, 값은 cosine)."""
    import torch

    E = torch.from_numpy(emb.astype(np.float32))
    rows, cols, vals = [], [], []
    for s in range(0, N_ITEMS, block):
        e = min(s + block, N_ITEMS)
        S = E[s:e] @ E.T
        S[torch.arange(e - s), torch.arange(s, e)] = -1
        v, idx = S.topk(top_k, dim=1)
        rows.append(np.repeat(np.arange(s, e), top_k)); cols.append(idx.numpy().ravel()); vals.append(v.numpy().ravel())
    vals = np.maximum(np.concatenate(vals), 0)
    return sp.csr_matrix((vals, (np.concatenate(rows), np.concatenate(cols))), shape=(N_ITEMS, N_ITEMS))


def last_top(hist, users, W, top=100):
    """마지막 책(실제 순서) 한 권의 이웃에서 본 책을 뺀 상위 top개."""
    from src.features import reverse_tie_blocks, user_seqs

    real = user_seqs(reverse_tie_blocks(hist))
    seen = hist.groupby("user_id")["book_id"].agg(lambda s: set(s.to_numpy()))
    W = W.tocsr()
    top_b = np.full((len(users), top), -1, dtype=np.int64)
    top_s = np.zeros((len(users), top), dtype=np.float32)
    for i, u in enumerate(users):
        r = W[real[u][-1]]
        o = np.argsort(-r.data, kind="stable")
        b = [(c, v) for c, v in zip(r.indices[o], r.data[o]) if c not in seen[u]][:top]
        top_b[i, :len(b)] = [c for c, _ in b]
        top_s[i, :len(b)] = [v for _, v in b]
    return top_b, top_s


def knn(out):
    W = neighbors(np.load(out / "qwen06b.npy"))
    sp.save_npz(out / "nbr100.npz", W)
    df = load_interactions()
    for k in env_folds():
        hist, target = leave_last_out(df, k)
        users, y = target.index.to_numpy(), target.to_numpy()
        for name, f in (("last", last_top), ("u20", user_top)):
            b, s = f(hist, users, W)
            np.savez_compressed(out / f"{name}_top{k}.npz", users=users, books=b, scores=s, y=y)
            e = evaluate(b[:, :20], y)
            print(f"fold{k} {name}: ndcg20 {e['ndcg20']:.4f}, hit1 {e['hit1']:.4f}, hit20 {e['hit20']:.4f}, "
                  f"hit100 {(b == y[:, None]).any(1).mean():.4f}", flush=True)


# (텍스트 출처, 점수 변환, 텍스트 비중). 나머지는 기준 blend 비율(0.25, 0.25, 0.5)을 같은 비율로 줄인다.
# 첫 측정(sum_norm 0.03-0.2)이 0.2까지 계속 올라 비중을 넓히고, cosine이 고르게 퍼져 sum_norm으로는 차이가 작아 softmax(cos / 0.05)도 본다
COMBOS = [(n, "sum", x) for n in ("last", "u20") for x in (0.0, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4)]
COMBOS += [(n, "t0.05", x) for n in ("last", "u20") for x in (0.1, 0.2, 0.3)]
TRANSFORM = {"sum": sum_norm, "t0.05": lambda c: softmax(c / 0.05)}


def evaluate_blend(out, blend_dir, sas_dir, ease_dir, only=None):
    combos = [c for c in COMBOS if only is None or c[1:] in only or c[2] == 0.0]
    per = {c: [] for c in combos}
    for k in (1, 2, 3):
        t = np.load(blend_dir / f"e036_top{k}.npz")
        y = t["y"]
        s = np.load(sas_dir / f"top{k}_len200_drop02.npz")
        e = np.load(ease_dir / f"ease100_top{k}.npz")
        src = {n: np.load(out / f"{n}_top{k}.npz") for n in ("last", "u20")}
        assert all((x["users"] == t["users"]).all() for x in [e, *src.values()])
        for n, f, x in combos:
            w = (0.25 * (1 - x), 0.25 * (1 - x), 0.5 * (1 - x), x)
            books = [t["books"], s["books"], e["books"], src[n]["books"]]
            probs = [sum_norm(t["scores"]), softmax(s["scores"]), sum_norm(e["scores"]), TRANSFORM[f](src[n]["scores"])]
            per[(n, f, x)].append(ndcg_per_user(blend_many(books, probs, w), y))
        print(f"fold{k} 끝", flush=True)
    base = per[combos[0]]
    for (n, f, x), v in per.items():
        d = paired(v, base)
        print(f"{n} {f} 텍스트 {x:.2f}: 평균 {np.mean([a.mean() for a in v]):.4f}, 기준 대비 fold "
              + ", ".join(f"{a:+.4f}" for a in d["fold"]) + f", 합산 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "embed":
        embed(out)
    elif cmd == "knn":
        knn(out)
    else:
        # 일곱 번째 인자 이후는 다시 잴 (변환, 비중) 목록. 예: sum:0.3 t0.05:0.1
        only = [(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[6:]] or None
        evaluate_blend(out, *(Path(x) for x in sys.argv[3:6]), only=only)
