"""SASRec 구조와 학습 설정 튜닝.

fold5(끝에서 5번째 정답)에서 단계별로 한 축씩 바꿔 보고, 지금 설정보다 단독 NDCG@20이 MARGIN 이상 높을 때만 바꾼 뒤 다음 단계로 간다.
fold5는 reranker 학습, early stopping, 보고에 쓰지 않아 튜닝에 쓴다. seed 1개로 거르고, 고른 설정은 seed 3개로 fold0-4 출력을 다시 만든다.
입력 기록이 2건 미만인 사용자(fold5 입력이 비거나 early stopping 정답만 있는 사용자)는 뺀다.
GPU 서버: CUDA_VISIBLE_DEVICES=N python -u -m experiments.sasrec_fold5 results/sasrec_fold5
trial 결과는 results/sasrec_fold5/trials.jsonl에 쌓이고, 이미 있는 설정은 다시 돌리지 않는다.
MARGIN 근처라 seed를 늘려 볼 설정은 best.json 위의 변경을 JSON으로 준다. SEED=n이면 seed n으로 best.json 설정과 그 변경을 함께 돌린다.
         SEED=1 CUDA_VISIBLE_DEVICES=N python -u -m experiments.sasrec_fold5 results/sasrec_fold5 '{"ls": 0.1}'
변형 거르기(서버 CPU): near는 seed 0 차이가 0 초과 MARGIN 미만인 변경(seed 1로 다시 잴 것)을 한 줄에 하나씩 내고,
pick은 주어진 순서에서 처음으로 통과한(seed 0 차이가 MARGIN 이상이거나 seed 0, 1 평균 차이가 MARGIN 이상) 변경을 낸다.
         python -m experiments.sasrec_fold5 near|pick results/sasrec_fold5 '{"attr": "dif"}' '{"attr": "in"}' ...
BASE='{"attr": "inout"}'처럼 주면 checks, near, pick, passing, best의 기준 설정을 best.json 위에 그 변경을 겹친 것(A2)으로 둔다.
passing은 통과한 변경을 모두 내고, best는 통과한 변경 중 seed 0(있으면 seed 0, 1 평균) 차이가 가장 큰 것 하나를 낸다.
checks에 {"tta_run": [{"name": .., "kind": "mask"|"noise", "sigma": .., "m": .., "w0": ..}, ...]}를 주면 기준 설정을 한 번 학습해
TTA 변형마다 {**기준, "tta": 이름} trial로 기록한다(원래 판은 "tta": "none").
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.data import load_interactions
from src.metrics import evaluate
from src.split import leave_last_out

# 튜닝 시작 설정(sliding window)
START = dict(d=64, blocks=2, heads=1, ffn=1, bs=128, lr=1e-3, dropout=0.2, wd=0.0, ls=0.0, max_len=200, mask_seen=False)
# seed 간 sd가 단독 0.0014라 이보다 작은 차이는 같은 것으로 본다
MARGIN = 0.003


# 단계별 후보. 앞 단계에서 고른 설정(cur) 위에서 한 축씩 바꾼다
STAGES = [
    ("mask", lambda cur: [dict(mask_seen=v) for v in (False, True)]),
    ("size", lambda cur: [dict(d=d, blocks=b, heads=d // 64) for d in (64, 128, 256) for b in (2, 3)]),
    ("ffn", lambda cur: [dict(ffn=f) for f in (1, 4)]),
    ("batch_lr", lambda cur: [dict(bs=b, lr=l) for b, l in ((128, 1e-3), (256, 1e-3), (256, 2e-3), (512, 2e-3), (128, 5e-4))]),
    ("dropout", lambda cur: [dict(dropout=p) for p in ((0.1, 0.2, 0.3) if cur["d"] < 256 else (0.2, 0.3, 0.5))]),
    ("wd", lambda cur: [dict(wd=w) for w in (0.0, 0.01, 0.1)]),
    ("ls", lambda cur: [dict(ls=v) for v in (0.0, 0.1)]),
    # 300은 d 256, micro 128에서 GPU 24GB를 넘는다
    ("max_len", lambda cur: [dict(max_len=v) for v in (100, 200)]),
]


def key(cfg, seed=0):
    return json.dumps({**cfg, "seed": seed} if seed else cfg, sort_keys=True)


def base_cfg(out):
    """best.json 설정 위에 BASE 변경을 겹친 비교 기준(BASE가 inout이면 A2)"""
    cur = json.loads((out / "best.json").read_text(encoding="utf-8"))["cfg"]
    return {**cur, **json.loads(os.environ.get("BASE", "{}"))}


def main(out, checks):
    from src.sasrec import fit_predict
    from src.seed import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    log = out / "trials.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[key(r["cfg"], r.get("seed", 0))] = r["ndcg20"]

    df = load_interactions()
    hist, target = leave_last_out(df, 5)
    n = hist.groupby("user_id").size()
    users = n.index[n >= 2].to_numpy()
    y = target.reindex(users).to_numpy()
    hist = hist[hist.user_id.isin(users)]
    print(f"fold5 사용자 {len(users):,}명(입력 2건 이상), 입력 {len(hist):,}행", flush=True)

    def record(cfg, seed, books, val, t0):
        e = evaluate(books[:, :20], y)
        r = {"cfg": cfg, "seed": seed, "ndcg20": e["ndcg20"], "se": e["se"], "hit1": e["hit1"], "val": val,
             "minutes": (time.time() - t0) / 60}
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  {cfg} seed {seed} -> fold5 ndcg20 {e['ndcg20']:.4f}, {r['minutes']:.0f}분", flush=True)
        done[key(cfg, seed)] = e["ndcg20"]
        return e["ndcg20"]

    def fit(cfg, seed, **extra):
        seed_everything(seed)
        from experiments.sasrec_tune import model_args
        kw = model_args(cfg)
        bs, lr, wd, ls, mask = kw.pop("bs"), kw.pop("lr"), kw.pop("wd"), kw.pop("ls"), kw.pop("mask_seen")
        return fit_predict(hist, users, bs=bs, lr=lr, wd=wd, ls=ls, mask_seen=mask, sample="window",
                           log=lambda m: print("   ", m, flush=True), **kw, **extra)

    def run(cfg, seed=0):
        k = key(cfg, seed)
        if k in done:
            return done[k]
        t0 = time.time()
        books, val = fit(cfg, seed)
        return record(cfg, seed, books, val, t0)

    def run_tta(cfg, seed, specs):
        """기준 설정을 한 번 학습하고 TTA 변형마다 trial로 기록한다"""
        if all(key({**cfg, "tta": s["name"]}, seed) in done for s in specs):
            return
        t0 = time.time()
        res, val = fit(cfg, seed, tta=[(s["name"], {x: s[x] for x in ("kind", "sigma", "m", "w0")}) for s in specs])
        for name, books in res.items():
            record({**cfg, "tta": name}, seed, books, val, t0)

    if checks:
        cur = base_cfg(out)
        seed = int(os.environ.get("SEED", "1"))
        base = run(cur, seed)
        for o in checks:
            if "tta_run" in o:
                run_tta(cur, seed, o["tta_run"])
                for sp in o["tta_run"]:
                    print(f"seed {seed} tta {sp['name']}: {done[key({**cur, 'tta': sp['name']}, seed)] - base:+.4f}", flush=True)
                continue
            print(f"seed {seed} {o}: {run({**cur, **o}, seed) - base:+.4f}", flush=True)
        return

    cur = dict(START)
    cur_score = run(cur)
    for name, opts in STAGES:
        opts = opts(cur)
        print(f"[{name}] 지금 {cur_score:.4f}", flush=True)
        best, best_score = cur, cur_score
        for o in opts:
            cfg = {**cur, **o}
            s = run(cfg)
            if s > best_score + (MARGIN if best is cur else 0):
                best, best_score = cfg, s
        if best is not cur:
            cur, cur_score = best, best_score
        print(f"[{name}] 고름 {cur} {cur_score:.4f}", flush=True)
    (out / "best.json").write_text(json.dumps({"cfg": cur, "ndcg20": cur_score}), encoding="utf-8")
    print("튜닝 끝", flush=True)


def screen(cmd, out, checks):
    done = {}
    for line in (out / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done[key(r["cfg"], r.get("seed", 0))] = r["ndcg20"]
    cur = base_cfg(out)
    top, top_d = None, None
    for o in checks:
        cfg = {**cur, **o}
        if key(cfg, 0) not in done:  # trial이 실패한 변경은 통과하지 못한 것으로 본다
            continue
        d0 = done[key(cfg, 0)] - done[key(cur, 0)]
        if cmd == "near" and 0 < d0 < MARGIN:
            print(json.dumps(o))
        d1 = done[key(cfg, 1)] - done[key(cur, 1)] if key(cfg, 1) in done and key(cur, 1) in done else None
        ok = d0 >= MARGIN or (d1 is not None and (d0 + d1) / 2 >= MARGIN)
        if cmd == "pick" and ok:
            print(json.dumps(o))
            return
        if cmd == "passing" and ok:
            print(json.dumps(o))
        d = d0 if d1 is None else (d0 + d1) / 2
        if cmd == "best" and ok and (top_d is None or d > top_d):
            top, top_d = o, d
    if cmd == "best" and top is not None:
        print(json.dumps(top))


if __name__ == "__main__":
    if sys.argv[1] in ("near", "pick", "passing", "best"):
        screen(sys.argv[1], Path(sys.argv[2]), [json.loads(a) for a in sys.argv[3:]])
    else:
        main(Path(sys.argv[1]), [json.loads(a) for a in sys.argv[2:]])
