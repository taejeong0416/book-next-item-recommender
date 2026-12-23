"""표지 이미지 1차 검사.

image_url 표지(nophoto 제외)를 받아 고정 image encoder(SigLIP, CLIP)로 임베딩하고, nophoto 책을 채우는 판마다 마지막 책, 끝 5권 평균,
끝 20권 1/j 가중 kNN을 만든다. 판(encoder, 채우기, 집계)은 fold5에서 출처 단독 recall@50으로 고르고 fold7에서 상위 3개의 순위를
다시 본다. 고른 판으로 fold1 1차 검사를 하고, 표지 kNN과 텍스트 kNN(같은 세 집계)이
상위 K 안에 잡는 정답을 겹쳐 표지만 잡는 정답 비율을 전체, 정답 책 인기 하위 1/3, 사용자 이력 길이 하위 1/3로 나눠 낸다.
nophoto 표지는 외부에서 채우지 않는다. 채우기는 그 fold 입력 이력만 쓴다.
채우기 방식은 Malitesta et al., CIKM 2024를 따르고, ppr은 논문의 정규화 대신 원래 값으로 돌아가는 표준 PPR 꼴이다.

서버:
  python -u -m experiments.cover_emb fetch results/covers
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.cover_emb embed results/covers siglip|clip
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.cover_emb select results/covers
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.cover_emb report results/covers
"""
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from experiments.text_emb import last_top
from src.cf import N_ITEMS, user_top
from src.data import load_books, load_interactions
from src.features import parse_series, reverse_tie_blocks, user_seqs
from src.metrics import evaluate
from src.split import leave_last_out

ENC = {"siglip": "google/siglip-so400m-patch14-384", "clip": "openai/clip-vit-large-patch14"}
WORKERS = 16
SELECT, CONFIRM, REPORT = 5, 7, 1
TOP_CONFIRM = 3
# 채우기 판: (이름, 방식, 이웃 수 k, 전파 횟수 T, 확산 계수 α)
FILLS = [("none", "none", 0, 0, 0.0), ("mean", "mean", 0, 0, 0.0), ("series", "series", 0, 0, 0.0)]
FILLS += [(f"nb{k}", "neigh", k, 1, 0.0) for k in (10, 30, 100)]
FILLS += [(f"mh30t{t}", "multihop", 30, t, 0.0) for t in (1, 5, 10)]
FILLS += [(f"ppr30a{a}", "ppr", 30, 10, a) for a in (0.1, 0.5, 0.9)]
KS = (20, 50, 100)
TEXT_W = Path("results/text_emb/nbr100.npz")


def fetch(out):
    """표지가 있는 책의 image_url을 받아 out/img/<book_id>.jpg로 둔다. 이미 받은 파일은 건너뛴다"""
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    bk = load_books(clean=True)
    todo =[(b, u) for b, u, h in zip(bk.book_id, bk.image_url, bk.has_cover) if h and not (img / f"{b}.jpg").exists()]

    def get(item):
        b, u = item
        for _ in range(3):
            try:
                with urllib.request.urlopen(u, timeout=20) as r:
                    (img / f"{b}.jpg").write_bytes(r.read())
                return None
            except Exception:
                time.sleep(2)
        return int(b)

    with ThreadPoolExecutor(WORKERS) as ex:
        fail = [b for b in ex.map(get, todo) if b is not None]
    (out / "fetch_fail.json").write_text(json.dumps(fail))
    print(f"표지 {int(bk.has_cover.sum())}권 중 이번에 {len(todo)}권 요청, 실패 {len(fail)}권", flush=True)


def embed(out, enc):
    """표지 embedding(L2 정규화, float16). 표지가 없거나 열지 못한 책은 has가 False이고 행은 0이다"""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    model = AutoModel.from_pretrained(ENC[enc], dtype=torch.float16).cuda().eval()
    proc = AutoImageProcessor.from_pretrained(ENC[enc])  # 이미지 쪽만 쓴다(SigLIP tokenizer는 sentencepiece가 필요하다)
    has = np.array([(out / "img" / f"{b}.jpg").exists() for b in range(N_ITEMS)])
    ids = np.flatnonzero(has)
    E = None
    for s in range(0, len(ids), 128):
        imgs, ok = [], []
        for b in ids[s:s + 128]:
            try:
                imgs.append(Image.open(io.BytesIO((out / "img" / f"{b}.jpg").read_bytes())).convert("RGB"))
                ok.append(b)
            except Exception:
                has[b] = False
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt")["pixel_values"].cuda().half()
            f = model.get_image_features(pixel_values=x)
            f = f if torch.is_tensor(f) else f.pooler_output
            f = torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy()
        if E is None:
            E = np.zeros((N_ITEMS, f.shape[1]), np.float16)
        E[ok] = f
    np.save(out / f"{enc}.npy", E)
    np.save(out / f"{enc}_has.npy", has)
    print(f"{enc}: 임베딩 {has.sum()}권, 차원 {E.shape[1]}", flush=True)


def graph(hist, k):
    """입력 이력의 공동 읽기 수 item-item 그래프. 행마다 상위 k개를 남기고 대칭으로 만든다"""
    X = sp.csr_matrix((np.ones(len(hist), np.float32), (hist.user_id.to_numpy(), hist.book_id.to_numpy())),
                      shape=(int(hist.user_id.max()) + 1, N_ITEMS))
    X.data[:] = 1
    G = (X.T @ X).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    rows, cols, vals = [], [], []
    for i in range(N_ITEMS):
        s, e = G.indptr[i], G.indptr[i + 1]
        o = np.argpartition(-G.data[s:e], k)[:k] if e - s > k else np.arange(e - s)
        rows.append(np.full(len(o), i))
        cols.append(G.indices[s:e][o])
        vals.append(G.data[s:e][o])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N_ITEMS, N_ITEMS))
    return A.maximum(A.T).tocsr()


def series_mean(F, has):
    """같은 regex 시리즈 키 책 중 표지가 있는 책의 평균으로 채운다. 키가 없거나 표지 있는 같은 시리즈가 없으면 그대로 0"""
    keys = [parse_series(t) for t in load_books().sort_values("book_id").title]
    df = pd.DataFrame({"key": [k[0] if k else None for k in keys], "has": has}).reset_index()
    G = F.copy()
    for _, g in df[df.key.notna()].groupby("key"):
        h, m = g["index"][g.has].to_numpy(), g["index"][~g.has].to_numpy()
        if len(h) and len(m):
            G[m] = F[h].mean(0)
    return G


def fill(E, has, how, A=None, T=0, a=0.0):
    F = np.where(has[:, None], E.astype(np.float32), 0)
    if how == "mean":
        F[~has] = F[has].mean(0)
    elif how == "series":
        F = series_mean(F, has)
    elif how == "neigh":
        deg = np.asarray(A.sum(1)).ravel()
        F[~has] = (sp.diags(1 / np.maximum(deg, 1e-9)) @ A @ F)[~has]
    elif how in ("multihop", "ppr"):
        d = 1 / np.sqrt(np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9))
        S = sp.diags(d) @ A @ sp.diags(d)
        F0 = F.copy()
        for _ in range(T):
            P = S @ F
            F = a * F0 + (1 - a) * P if how == "ppr" else P
            F[has] = F0[has]
    n = np.linalg.norm(F, axis=1, keepdims=True)
    return np.where(n > 0, F / np.maximum(n, 1e-9), 0).astype(np.float32)


def neighbors(F, top_k=100, block=4096):
    """item 간 cosine top-k 이웃(자기 자신 제외, 0 이하 값은 버림). experiments/text_emb.py neighbors의 GPU 판"""
    import torch

    E = torch.from_numpy(F).cuda()
    rows, cols, vals = [], [], []
    for s in range(0, N_ITEMS, block):
        e = min(s + block, N_ITEMS)
        S = E[s:e] @ E.T
        S[torch.arange(e - s), torch.arange(s, e)] = -1
        v, idx = S.topk(top_k, dim=1)
        rows.append(np.repeat(np.arange(s, e), top_k))
        cols.append(idx.cpu().numpy().ravel())
        vals.append(v.cpu().numpy().ravel())
    W = sp.csr_matrix((np.maximum(np.concatenate(vals), 0), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(N_ITEMS, N_ITEMS))
    W.eliminate_zeros()
    return W


def last5_top(hist, users, W, top=100, block=2000):
    """끝 5권 이웃 점수의 평균에서 본 책을 뺀 상위 top개(src/cf.py user_top과 같은 계산, 가중만 1/5로 같다)"""
    real = user_seqs(reverse_tie_blocks(hist))
    seen = hist.groupby("user_id")["book_id"].agg(lambda s: np.unique(s.to_numpy()))
    r_, c_, v_ = [], [], []
    for i, u in enumerate(users):
        items = real[u][-5:]
        r_.append(np.full(len(items), i)); c_.append(items); v_.append(np.full(len(items), 1 / len(items)))
    Xu = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(len(users), N_ITEMS))
    top_b = np.full((len(users), top), -1, dtype=np.int64)
    top_s = np.zeros((len(users), top), dtype=np.float32)
    for s in range(0, len(users), block):
        D = (Xu[s:s + block] @ W).toarray()
        for i, u in enumerate(users[s:s + block]):
            D[i, seen[u]] = 0
        idx = np.argpartition(-D, top, axis=1)[:, :top]
        v = np.take_along_axis(D, idx, 1)
        o = np.argsort(-v, axis=1, kind="stable")
        idx, v = np.take_along_axis(idx, o, 1), np.take_along_axis(v, o, 1)
        top_b[s:s + block] = np.where(v > 0, idx, -1)
        top_s[s:s + block] = np.where(v > 0, v, 0)
    return top_b, top_s


AGGS = {"last": last_top, "last5": last5_top, "u20": user_top}


class Fold:
    def __init__(self, df, k):
        self.k = k
        self.hist, target = leave_last_out(df, k)
        self.users, self.y = target.index.to_numpy(), target.to_numpy()
        self.graphs = {}

    def graph(self, k):
        if k not in self.graphs:
            self.graphs[k] = graph(self.hist, k)
        return self.graphs[k]

    def run(self, out, W, name, aggs=AGGS):
        """W 이웃으로 집계별 상위 100개를 out/<name>_<집계>_top<fold>.npz로 남기고 단독 recall@50을 낸다"""
        rec = {}
        for agg in aggs:
            p = out / f"{name}_{agg}_top{self.k}.npz"
            if p.exists():
                b = np.load(p)["books"]
            else:
                b, s = AGGS[agg](self.hist, self.users, W)
                np.savez_compressed(p, users=self.users, books=b, scores=s, y=self.y)
            rec[agg] = float((b[:, :50] == self.y[:, None]).any(1).mean())
            print(f"fold{self.k} {name} {agg}: recall@50 {rec[agg]:.4f}, ndcg20 {evaluate(b[:, :20], self.y)['ndcg20']:.4f}",
                  flush=True)
        return rec


def image_W(out, f, enc, fl):
    name, how, k, T, a = fl
    E, has = np.load(out / f"{enc}.npy"), np.load(out / f"{enc}_has.npy")
    return neighbors(fill(E, has, how, f.graph(k) if k else None, T, a))


def select(out):
    """fold5에서 판마다 출처 단독 recall@50을 재고, 상위 3개를 fold7에서 다시 재 고른 판을 select.json에 쓴다"""
    df = load_interactions()
    encs = [e for e in ENC if (out / f"{e}.npy").exists()]
    f5 = Fold(df, SELECT)
    f5.run(out, sp.load_npz(TEXT_W), "text")
    score = {}
    for enc in encs:
        for fl in FILLS:
            for agg, r in f5.run(out, image_W(out, f5, enc, fl), f"{enc}_{fl[0]}").items():
                score[(enc, fl[0], agg)] = r
    top = sorted(score, key=score.get, reverse=True)[:TOP_CONFIRM]
    f7 = Fold(df, CONFIRM)
    conf = {}
    for enc, fn, agg in top:
        fl = next(x for x in FILLS if x[0] == fn)
        conf[(enc, fn, agg)] = f7.run(out, image_W(out, f7, enc, fl), f"{enc}_{fn}", [agg])[agg]
    # fold7에서 fold5 1위가 상위 3개 중 1위가 아니면 두 fold recall@50 평균 1위를 고른다
    best = top[0] if max(conf, key=conf.get) == top[0] else max(top, key=lambda c: score[c] + conf[c])
    res = {"fold5": {"/".join(c): v for c, v in sorted(score.items(), key=lambda x: -x[1])},
           "fold7": {"/".join(c): v for c, v in conf.items()}, "고른 판": "/".join(best)}
    (out / "select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"고른 판 {best}, fold5 {score[best]:.4f}, fold7 {conf[best]:.4f}", flush=True)


def report(out):
    """고른 판과 같은 encoder, 집계의 결측 그대로 판으로 fold1 출력을 만들고, 텍스트 kNN과의 정답 겹침을 check.json에 쓴다"""
    enc, fn, agg = json.loads((out / "select.json").read_text(encoding="utf-8"))["고른 판"].split("/")
    df = load_interactions()
    f1 = Fold(df, REPORT)
    f1.run(out, sp.load_npz(TEXT_W), "text")
    names = list(dict.fromkeys([fn, "none"]))
    for n in names:
        f1.run(out, image_W(out, f1, enc, next(x for x in FILLS if x[0] == n)), f"{enc}_{n}", [agg])
    y = f1.y
    pop = f1.hist.book_id.value_counts().reindex(np.arange(N_ITEMS), fill_value=0).to_numpy()
    ylen = f1.hist.groupby("user_id").size().reindex(f1.users).to_numpy()
    tail_item = pop[y] <= np.quantile(pop[y], 1 / 3)
    short_user = ylen <= np.quantile(ylen, 1 / 3)
    txt = [np.load(out / f"text_{a}_top{REPORT}.npz")["books"] for a in AGGS]
    # 그래프 전파로 채운 embedding은 협업 신호를 담으므로 정답 책과 마지막 책이 둘 다 실제 표지인 쌍을 따로 센다
    has = np.load(out / f"{enc}_has.npy")
    real = user_seqs(reverse_tie_blocks(f1.hist))
    pair = has[y] & has[np.array([real[u][-1] for u in f1.users])]
    res = {"고른 판": f"{enc}/{fn}/{agg}", "정답 책 인기 하위 1/3 경계": float(np.quantile(pop[y], 1 / 3)),
           "이력 길이 하위 1/3 경계": float(np.quantile(ylen, 1 / 3)), "실제 표지 쌍 비율": round(float(pair.mean()), 5)}
    for n in names:
        b = np.load(out / f"{enc}_{n}_{agg}_top{REPORT}.npz")["books"]
        r = {"ndcg20": round(float(evaluate(b[:, :20], y)["ndcg20"]), 5)}
        for K in KS:
            img = (b[:, :K] == y[:, None]).any(1)
            tx = np.any([(t[:, :K] == y[:, None]).any(1) for t in txt], axis=0)
            only = img & ~tx
            r[f"top{K}"] = {"표지 적중": round(img.mean(), 5), "텍스트 적중": round(tx.mean(), 5), "표지만": round(only.mean(), 5),
                            "표지만 실제 표지 쌍": round((only & pair).mean(), 5),
                            "표지만 인기 하위": round(only[tail_item].mean(), 5), "표지만 나머지": round(only[~tail_item].mean(), 5),
                            "표지만 짧은 이력": round(only[short_user].mean(), 5), "표지만 나머지 이력": round(only[~short_user].mean(), 5)}
        res[f"{enc}_{n}_{agg}"] = r
        print(n, json.dumps(r, ensure_ascii=False), flush=True)
    (out / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "fetch":
        fetch(out)
    elif cmd == "embed":
        embed(out, sys.argv[3])
    elif cmd == "select":
        select(out)
    elif cmd == "report":
        report(out)
