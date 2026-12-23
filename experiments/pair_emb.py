"""공동 독서 쌍 contrastive fine-tune 텍스트 embedding 1차 검사.

쌍은 fold7 입력 이력(사용자별 끝 7건을 뺀 기록)에서만 만든다. 판을 고르는 fold5, 확인하는 fold7, 보고 fold1의 정답과 그 뒤 기록이
학습에 들어가지 않는다. Qwen3-Embedding-0.6B를 양방향 in-batch InfoNCE로 전체 fine-tune한 판(쌍 구성 넷), 고정 범용 embedding 위
projection 판, 범용 embedding에 ACE 특이값 축소를 건 판마다 마지막 책, 끝 5권 평균, 끝 20권 1/j 가중 kNN을 만든다. 판은 fold5 출처
단독 recall@50으로 고르고 fold7에서 상위 3개를 다시 본다. 고른 판으로 fold1 정답이
범용 텍스트 kNN(results/text_emb/qwen06b.npy)과 iknn이 못 잡는 몫인지 check.json에 쓴다.
NoteLLM 쌍 규칙은 NoteLLM, WWW 2024를 따르고, 공동 읽기 범위는 거리 5 창이다.

서버:
  python -u -m experiments.pair_emb pairs results/pair_emb
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.pair_emb ft results/pair_emb adj|note|noser|asym
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.pair_emb extend results/pair_emb adj|note|noser|asym
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.pair_emb proj results/pair_emb
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.pair_emb select results/pair_emb
  CUDA_VISIBLE_DEVICES=N python -u -m experiments.pair_emb report results/pair_emb
SAMPLE=<쌍 수>를 주면 표본 실행으로 쌍 수, checkpoint, projection 격자를 줄인다.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from experiments.cover_emb import Fold
from experiments.text_emb import MODEL, texts
from src.cf import N_ITEMS
from src.data import load_books, load_interactions
from src.features import parse_series, reverse_tie_blocks
from src.metrics import evaluate
from src.split import leave_last_out

PAIR_FOLD, SELECT, CONFIRM, REPORT = 7, 5, 7, 1
TOP_CONFIRM = 3
MAX_LEN, BATCH, LR, WARMUP = 128, 64, 2e-5, 100
LOG_SCALE0, MAX_SCALE, SCALE_LR, FIXED_SCALE = 3.0, 100.0, 1e-3, 20.0
WIN, NOTE_Q, NOTE_TOP, RECENT_WEEKS = 5, (0.01, 0.999), 10, 52
DIMS = (128, 256, 1024)
ACE_L = (0, 50, 5000)
KS = (20, 50, 100)
LOSS_WIN = 200
RAW = Path("results/text_emb/qwen06b.npy")
IKNN = Path("results/cf_blend/knn_top1.npz")
INSTRUCT = "Instruct: Given a comic book a reader just finished, retrieve the book the reader reads next\nQuery: "
# 전체 fine-tune 판: 이름 -> (쌍 구성, 비대칭 instruction)
FT = {"adj": ("adj", False), "note": ("note", False), "noser": ("noser", False), "asym": ("adj", True)}
PAIR_SETS = ("adj", "win5", "note", "noser", "notie", "w1n", "recent")
SAMPLE = int(os.environ.get("SAMPLE", "0"))
if SAMPLE:
    CKPTS, N_PAIRS, EXTEND = (SAMPLE // 2, SAMPLE), SAMPLE, 2 * SAMPLE
    GRID = {"lr": (1e-3,), "bs": (256,), "scale": ("learn",)}
    PROJ_SETS = ("adj", "note")
else:
    CKPTS, N_PAIRS, EXTEND = (25_000, 50_000, 100_000, 200_000), 200_000, 400_000
    GRID = {"lr": (1e-4, 1e-3, 1e-2), "bs": (64, 256, 1024), "scale": ("fix", "learn")}
    PROJ_SETS = PAIR_SETS
# 격자 끝이 골라지면 더 재는 값
WIDEN = {"lr": {1e-4: 1e-5, 1e-2: 1e-1}, "bs": {1024: 4096}}
ACE_WIDEN = 50_000


def series_codes():
    keys = [parse_series(t) for t in load_books().sort_values("book_id").title]
    k = pd.Series([x[0] if x else None for x in keys])
    return np.where(k.notna(), pd.factorize(k)[0], -1)


def pair_sets(hist):
    """fold7 입력 이력의 쌍 판마다 (앞 책, 뒤 책, 표본 가중 또는 None). 순서는 같은 시각 묶음을 뒤집은 실제 순서다"""
    h = reverse_tie_blocks(hist)
    u, b, t = h.user_id.to_numpy(), h.book_id.to_numpy().astype(np.int64), h.ts.to_numpy()
    n_u = pd.Series(u).map(pd.Series(u).value_counts()).to_numpy()

    def dist(d):
        return np.flatnonzero(u[d:] == u[:-d])

    i = dist(1)
    a, c = b[i], b[i + 1]
    ok = a != c
    sk = series_codes()
    out = {"adj": (a[ok], c[ok], None),
           "w1n": (a[ok], c[ok], 1 / n_u[i][ok]),
           "notie": (a[ok & (t[i] != t[i + 1])], c[ok & (t[i] != t[i + 1])], None)}
    same = (sk[a] >= 0) & (sk[a] == sk[c])
    out["noser"] = (a[ok & ~same], c[ok & ~same], None)
    rc = ok & (t[i] >= t.max() - RECENT_WEEKS * 7 * 86400)
    out["recent"] = (a[rc], c[rc], None)
    A, C, W = [], [], []
    for d in range(1, WIN + 1):
        j = dist(d)
        A.append(b[j]); C.append(b[j + d]); W.append(1 / n_u[j])
    A, C, W = np.concatenate(A), np.concatenate(C), np.concatenate(W)
    ok = A != C
    out["win5"] = (A[ok], C[ok], None)
    # NoteLLM: 공동 읽기 점수(사용자 1/N 가중 합), 상하한 분위 밖 제거, 책마다 상위 10개
    lo, hi = np.minimum(A[ok], C[ok]), np.maximum(A[ok], C[ok])
    sc = pd.Series(W[ok]).groupby(lo * N_ITEMS + hi).sum()
    q0, q1 = sc.quantile(NOTE_Q[0]), sc.quantile(NOTE_Q[1])
    sc = sc[(sc >= q0) & (sc <= q1)]
    key = sc.index.to_numpy()
    both = pd.DataFrame({"x": np.r_[key // N_ITEMS, key % N_ITEMS], "y": np.r_[key % N_ITEMS, key // N_ITEMS],
                         "s": np.r_[sc.to_numpy(), sc.to_numpy()]})
    both = both.sort_values(["x", "s"], ascending=[True, False]).groupby("x").head(NOTE_TOP)
    out["note"] = (both.x.to_numpy(), both.y.to_numpy(), None)
    return out


def pairs(out):
    """쌍 판마다 EXTEND개를 뽑아 out/pairs_<판>.npz로 둔다. 앞 N_PAIRS개가 학습, 나머지가 이어 학습 몫이다"""
    out.mkdir(parents=True, exist_ok=True)
    hist, _ = leave_last_out(load_interactions(), PAIR_FOLD)
    rng = np.random.default_rng(0)
    for name, (a, c, w) in pair_sets(hist).items():
        p = None if w is None else w / w.sum()
        # 가중 판은 복원 추출이어야 1/N 비율이 지켜진다
        idx = rng.choice(len(a), EXTEND, replace=w is not None or len(a) < EXTEND, p=p)
        np.savez(out / f"pairs_{name}.npz", a=a[idx], b=c[idx])
        print(f"쌍 {name}: 전체 {len(a)}개, 고유 책 {len(np.unique(np.r_[a, c]))}권", flush=True)


def info_nce(x, y, ia, ib, scale):
    """양방향 in-batch InfoNCE. 같은 책이 다른 자리에 있거나 앞 책 자신이 negative로 나오면 가린다"""
    import torch
    import torch.nn.functional as F

    n = len(x)
    eye = torch.eye(n, dtype=torch.bool, device=x.device)
    lab = torch.arange(n, device=x.device)
    m1 = ((ib[None, :] == ib[:, None]) | (ib[None, :] == ia[:, None])) & ~eye
    m2 = ((ia[None, :] == ia[:, None]) | (ia[None, :] == ib[:, None])) & ~eye
    l1 = F.cross_entropy((scale * x @ y.T).masked_fill(m1, float("-inf")), lab)
    l2 = F.cross_entropy((scale * y @ x.T).masked_fill(m2, float("-inf")), lab)
    return (l1 + l2) / 2


def encode(model, tx, prefix=""):
    import torch

    model.eval()
    order = np.argsort([len(t) for t in tx])[::-1]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        E = model.encode([prefix + tx[i] for i in order], batch_size=256, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False)
    model.train()
    emb = np.empty_like(E)
    emb[order] = E
    return emb.astype(np.float16)


def finetune(out, v, start, stop):
    """판 v를 쌍 start부터 stop까지 학습하고 checkpoint마다 out/emb_ft_<v>_<k>k.npy(비대칭이면 _q도)를 쓴다"""
    import torch
    from sentence_transformers import SentenceTransformer

    how, asym = FT[v]
    torch.manual_seed(0)
    model = SentenceTransformer(MODEL, device="cuda", model_kwargs={"torch_dtype": torch.float32})
    model.max_seq_length = MAX_LEN
    model[0].auto_model.gradient_checkpointing_enable()
    log_scale = torch.nn.Parameter(torch.tensor(LOG_SCALE0, device="cuda"))
    opt = torch.optim.AdamW([{"params": list(model.parameters()), "lr": LR}, {"params": [log_scale], "lr": SCALE_LR}])
    tx = texts()
    z = np.load(out / f"pairs_{how}.npz")
    A, C = z["a"], z["b"]
    state = out / f"ft_{v}_state.pt"
    losses = []
    if start:
        st = torch.load(state, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        with torch.no_grad():
            log_scale.copy_(st["log_scale"])
        losses = list(np.load(out / f"ft_{v}_loss.npy"))

    def save(k):
        name = f"ft_{v}_{k // 1000}k" if k >= 1000 else f"ft_{v}_{k}"
        np.save(out / f"emb_{name}.npy", encode(model, tx))
        if asym:
            np.save(out / f"emb_{name}_q.npy", encode(model, tx, INSTRUCT))
        print(f"  checkpoint {name} ({time.strftime('%H:%M')})", flush=True)

    if not start and v == "adj":
        save(0)
    model.train()
    t0 = time.time()
    for s in range(start, stop, BATCH):
        step = s // BATCH
        for g, base in zip(opt.param_groups, (LR, SCALE_LR)):
            g["lr"] = base * min(1.0, (step + 1) / WARMUP)
        ia, ib = A[s:s + BATCH], C[s:s + BATCH]
        f = model.tokenize([(INSTRUCT if asym else "") + tx[i] for i in ia] + [tx[i] for i in ib])
        f = {k: (x.cuda() if torch.is_tensor(x) else x) for k, x in f.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(f)["sentence_embedding"]
        e = torch.nn.functional.normalize(e.float(), dim=1)
        scale = log_scale.clamp(max=float(np.log(MAX_SCALE))).exp()
        loss = info_nce(e[:len(ia)], e[len(ia):], torch.from_numpy(ia).cuda(), torch.from_numpy(ib).cuda(), scale)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
        if step % 100 == 0:
            print(f"  step {step} loss {np.mean(losses[-100:]):.4f} scale {scale.item():.2f} "
                  f"{(time.time() - t0) / (step - start // BATCH + 1):.2f}초/step, "
                  f"최대 GPU 메모리 {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB", flush=True)
        for k in (*CKPTS, EXTEND):
            if s < k <= s + BATCH:
                save(k)
    np.save(out / f"ft_{v}_loss.npy", np.array(losses, np.float32))
    if stop == N_PAIRS:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "log_scale": log_scale.detach()}, state)
    print(f"{v}: 처음 {LOSS_WIN} step loss {np.mean(losses[:LOSS_WIN]):.4f}, 마지막 {np.mean(losses[-LOSS_WIN:]):.4f}",
          flush=True)


def neighbors(Q, D, top_k=100, block=4096):
    """query 행 Q와 문서 행 D의 cosine top-k 이웃(자기 자신 제외, 0 이하 값은 버림). experiments/cover_emb.py neighbors의 비대칭 판"""
    import torch

    q, d = torch.from_numpy(np.ascontiguousarray(Q, np.float32)).cuda(), torch.from_numpy(np.ascontiguousarray(D, np.float32)).cuda()
    rows, cols, vals = [], [], []
    for s in range(0, N_ITEMS, block):
        e = min(s + block, N_ITEMS)
        S = q[s:e] @ d.T
        S[torch.arange(e - s), torch.arange(s, e)] = -1
        v, idx = S.topk(top_k, dim=1)
        rows.append(np.repeat(np.arange(s, e), top_k))
        cols.append(idx.cpu().numpy().ravel())
        vals.append(v.cpu().numpy().ravel())
    W = sp.csr_matrix((np.maximum(np.concatenate(vals), 0), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(N_ITEMS, N_ITEMS))
    W.eliminate_zeros()
    return W


def unit(E):
    E = E.astype(np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def ace(lam):
    """범용 embedding에 ACE 특이값 축소 sqrt(σ²/(σ²+λ))를 건다(ACE, SIGIR 2026). λ 0은 완전 whitening이다"""
    U, S, _ = np.linalg.svd(np.load(RAW).astype(np.float32), full_matrices=False)
    return unit(U * np.sqrt(S ** 2 / (S ** 2 + lam)))


def embedding(out, name):
    """판 이름에서 (Q, D)를 만든다. ft 판은 _d<차원>으로 앞 차원만 쓴다(MRL)"""
    if name == "raw":
        E = unit(np.load(RAW))
        return E, E
    if name.startswith("ace"):
        E = ace(float(name[3:]))
        return E, E
    if name.startswith("ft_"):
        base, d = name.rsplit("_d", 1)
        D = np.load(out / f"emb_{base}.npy")[:, :int(d)]
        q = out / f"emb_{base}_q.npy"
        Q = np.load(q)[:, :int(d)] if q.exists() else D
        return unit(Q), unit(D)
    E = unit(np.load(out / f"emb_{name}.npy"))
    return E, E


def run(fold, out, name, aggs=("last", "last5", "u20")):
    """판 name의 fold 출력을 만들거나 읽어 집계별 recall@50을 낸다. 출력이 모두 있으면 이웃을 다시 계산하지 않는다"""
    need = any(not (out / f"{name}_{a}_top{fold.k}.npz").exists() for a in aggs)
    return fold.run(out, neighbors(*embedding(out, name)) if need else None, name, aggs)


def ft_select(out, v, ks):
    """판 v의 checkpoint ks를 fold5 1024차원 세 집계로 재고, 가장 좋은 checkpoint를 128, 256차원으로도 잰다"""
    f5 = Fold(load_interactions(), SELECT)
    names = [f"ft_{v}_{k // 1000}k" if k >= 1000 else f"ft_{v}_{k}" for k in ks]
    rec = {n: max(run(f5, out, f"{n}_d{DIMS[-1]}").values()) for n in names}
    best = max(rec, key=rec.get)
    for d in DIMS[:-1]:
        run(f5, out, f"{best}_d{d}")


def ft(out, v):
    finetune(out, v, 0, N_PAIRS)
    ft_select(out, v, ((0,) if v == "adj" else ()) + CKPTS)


def extend(out, v):
    finetune(out, v, N_PAIRS, EXTEND)
    ft_select(out, v, (EXTEND,))


def train_proj(E, a, c, lr, bs, scale, dim):
    """고정 범용 embedding 위 2층 MLP projection을 쌍 한 번 통과로 학습하고 모든 책의 출력을 낸다"""
    import torch

    torch.manual_seed(0)
    n = E.shape[1]
    mlp = torch.nn.Sequential(torch.nn.Linear(n, n), torch.nn.GELU(), torch.nn.Linear(n, dim)).cuda()
    log_scale = torch.nn.Parameter(torch.tensor(LOG_SCALE0, device="cuda"), requires_grad=scale == "learn")
    params = list(mlp.parameters()) + ([log_scale] if scale == "learn" else [])
    opt = torch.optim.AdamW(params, lr=lr)
    X = torch.from_numpy(E).cuda()
    for s in range(0, len(a), bs):
        ia, ib = torch.from_numpy(a[s:s + bs]).cuda(), torch.from_numpy(c[s:s + bs]).cuda()
        z = torch.nn.functional.normalize(mlp(X[torch.cat([ia, ib])]), dim=1)
        sc = log_scale.clamp(max=float(np.log(MAX_SCALE))).exp() if scale == "learn" else FIXED_SCALE
        loss = info_nce(z[:len(ia)], z[len(ia):], ia, ib, sc)
        loss.backward()
        opt.step()
        opt.zero_grad()
    with torch.no_grad():
        return torch.nn.functional.normalize(mlp(X), dim=1).cpu().numpy().astype(np.float16)


def proj(out):
    """projection 판: 인접 쌍에서 learning rate, batch, 척도 격자(끝이면 넓힘), 고른 설정으로 쌍 판마다, 고른 쌍 판으로 출력 차원"""
    E = unit(np.load(RAW))
    f5 = Fold(load_interactions(), SELECT)

    def one(ps, lr, bs, sc, dim, aggs):
        z = np.load(out / f"pairs_{ps}.npz")
        name = f"proj_{ps}_lr{lr:g}_b{bs}_{sc}_o{dim}"
        if not (out / f"emb_{name}.npy").exists():
            np.save(out / f"emb_{name}.npy", train_proj(E, z["a"][:N_PAIRS], z["b"][:N_PAIRS], lr, bs, sc, dim))
        return max(run(f5, out, name, aggs).values())

    grid = {(lr, bs, sc): one("adj", lr, bs, sc, DIMS[-1], ("last",))
            for lr in GRID["lr"] for bs in GRID["bs"] for sc in GRID["scale"]}
    lr, bs, sc = max(grid, key=grid.get)
    if lr in WIDEN["lr"]:
        grid[(WIDEN["lr"][lr], bs, sc)] = one("adj", WIDEN["lr"][lr], bs, sc, DIMS[-1], ("last",))
    if bs in WIDEN["bs"]:
        grid[(lr, WIDEN["bs"][bs], sc)] = one("adj", lr, WIDEN["bs"][bs], sc, DIMS[-1], ("last",))
    lr, bs, sc = max(grid, key=grid.get)
    print(f"projection 격자 고른 값 lr {lr:g}, batch {bs}, 척도 {sc}", flush=True)
    rec = {ps: one(ps, lr, bs, sc, DIMS[-1], ("last", "last5", "u20")) for ps in PROJ_SETS}
    best = max(rec, key=rec.get)
    for d in DIMS[:-1]:
        one(best, lr, bs, sc, d, ("last", "last5", "u20"))


def scores(out, k):
    """out의 fold k 출력 파일마다 (판, 집계) -> 단독 recall@50"""
    res = {}
    for p in sorted(out.glob(f"*_top{k}.npz")):
        name, agg = p.name[:-len(f"_top{k}.npz")].rsplit("_", 1)
        z = np.load(p)
        res[(name, agg)] = float((z["books"][:, :50] == z["y"][:, None]).any(1).mean())
    return res


def select(out):
    """범용 embedding과 ACE 판을 fold5에서 더 재고, 모든 판 중 상위 3개를 fold7에서 다시 재 고른 판을 select.json에 쓴다"""
    df = load_interactions()
    f5 = Fold(df, SELECT)
    run(f5, out, "raw")
    ace_rec = {lam: max(run(f5, out, f"ace{lam:g}").values()) for lam in ACE_L}
    if max(ace_rec, key=ace_rec.get) == ACE_L[-1]:
        run(f5, out, f"ace{ACE_WIDEN:g}")
    score = scores(out, SELECT)
    top = sorted(score, key=score.get, reverse=True)[:TOP_CONFIRM]
    f7 = Fold(df, CONFIRM)
    conf = {(n, a): run(f7, out, n, (a,))[a] for n, a in top}
    # fold7에서 fold5 1위가 상위 3개 중 1위가 아니면 두 fold recall@50 평균 1위를 고른다(experiments/cover_emb.py select와 같다)
    best = top[0] if max(conf, key=conf.get) == top[0] else max(top, key=lambda x: score[x] + conf[x])
    res = {"fold5": {"/".join(x): v for x, v in sorted(score.items(), key=lambda x: -x[1])},
           "fold7": {"/".join(x): v for x, v in conf.items()}, "고른 판": "/".join(best)}
    (out / "select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"고른 판 {best}, fold5 {score[best]:.4f}, fold7 {conf[best]:.4f}", flush=True)


def report(out):
    """고른 판과 범용 텍스트 세 집계의 fold1 출력을 만들고, 범용 텍스트와 iknn이 못 잡는 정답 비율을 check.json에 쓴다"""
    name, agg = json.loads((out / "select.json").read_text(encoding="utf-8"))["고른 판"].split("/")
    f1 = Fold(load_interactions(), REPORT)
    run(f1, out, name, (agg,))
    run(f1, out, "raw")
    y = f1.y
    kn = np.load(IKNN)
    assert (kn["users"] == f1.users).all()
    pop = f1.hist.book_id.value_counts().reindex(np.arange(N_ITEMS), fill_value=0).to_numpy()
    ylen = f1.hist.groupby("user_id").size().reindex(f1.users).to_numpy()
    nodesc = load_books(clean=True).sort_values("book_id").description.isna().to_numpy()
    segs = {"인기 하위 1/3": pop[y] <= np.quantile(pop[y], 1 / 3), "짧은 이력 1/3": ylen <= np.quantile(ylen, 1 / 3),
            "description 결측": nodesc[y]}
    b = np.load(out / f"{name}_{agg}_top{REPORT}.npz")["books"]
    raw = [np.load(out / f"raw_{a}_top{REPORT}.npz")["books"] for a in ("last", "last5", "u20")]
    res = {"고른 판": f"{name}/{agg}", "ndcg20": round(float(evaluate(b[:, :20], y)["ndcg20"]), 5),
           "범용 같은 집계 ndcg20": round(float(evaluate(np.load(out / f"raw_{agg}_top{REPORT}.npz")["books"][:, :20], y)["ndcg20"]), 5),
           "구간 비율": {k: round(float(m.mean()), 5) for k, m in segs.items()}}
    for K in KS:
        hit = (b[:, :K] == y[:, None]).any(1)
        rh = np.any([(r[:, :K] == y[:, None]).any(1) for r in raw], axis=0)
        kh = (kn["books"][:, :K] == y[:, None]).any(1)
        only = hit & ~rh & ~kh
        r = {"적중": round(float(hit.mean()), 5), "범용 적중": round(float(rh.mean()), 5), "iknn 적중": round(float(kh.mean()), 5),
             "범용 밖": round(float((hit & ~rh).mean()), 5), "범용과 iknn 밖": round(float(only.mean()), 5)}
        for k, m in segs.items():
            r[f"범용과 iknn 밖 {k}"] = round(float(only[m].mean()), 5)
            r[f"범용과 iknn 밖 나머지({k})"] = round(float(only[~m].mean()), 5)
        res[f"top{K}"] = r
        print(K, json.dumps(r, ensure_ascii=False), flush=True)
    for v in FT:
        p = out / f"ft_{v}_loss.npy"
        if p.exists():
            ls = np.load(p)
            res[f"loss {v}"] = {"처음": round(float(ls[:LOSS_WIN].mean()), 4), "마지막": round(float(ls[-LOSS_WIN:].mean()), 4),
                                "step": int(len(ls))}
    (out / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "pairs":
        pairs(out)
    elif cmd == "ft":
        ft(out, sys.argv[3])
    elif cmd == "extend":
        extend(out, sys.argv[3])
    elif cmd == "proj":
        proj(out)
    elif cmd == "select":
        select(out)
    elif cmd == "report":
        report(out)
    elif cmd == "need_extend":
        # 고른 판이 전체 fine-tune 끝 checkpoint면 그 판 이름을 낸다(사슬이 이어 학습한다)
        name = json.loads((out / "select.json").read_text(encoding="utf-8"))["고른 판"].split("/")[0]
        if name.startswith("ft_") and f"_{N_PAIRS // 1000}k_d" in name:
            print(name.split("_")[1])
