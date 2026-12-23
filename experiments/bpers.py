"""묶음 단위 관심 지속.

rerank3 후보 표에 묶음 네 개의 열을 붙인다. 이미 읽은 책은 정답이 될 수 없어 PERIS의 아이템 단위 관심 지속
(위키의 PERIS 논문 문서)을 시리즈, 저자, 출판사, 텍스트 군집 같은 책 묶음 단위로 옮겼다.
  bpa: 시리즈 키, 첫 저자, 출판사마다 마지막 등장 뒤 경과, 시기별 권 수, 감쇠 합, 연속 길이와 시리즈 미독 권 수, 출간 일정,
       사용자 끝 NG권 간격
  bpb: 묶음 단위마다 "다음 w권 안에 그 묶음 책이 있는가"를 맞힌 작은 GBDT 확률. fold k의 확률은 fold k+w의 입력과
       그 뒤 w권으로 학습한 모델로 내서 fold k의 정답과 그 뒤 기록을 쓰지 않는다
  bpc: 판형 표기를 뗀 시리즈 키, 둘째 이후 author ID, 텍스트 군집, 이벤트 접두어, 캐릭터 키의 bpa 경과 값
  bpd: 묶음 쪽 복귀율과 사용자 복귀 성향
경과와 창의 기준 시각은 사용자 마지막 기록이다.

서버 CPU: FOLDS=012346 python -u -m experiments.bpers feat results/rerank3   (cand{k}.pkl에 열을 붙인다)
         python -u -m experiments.bpers blendcheck results/rerank3          (지속 확률의 기준 blend 가중합, 기록만)
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.rerank import (BP_STATS, BP_UNITS_A, BP_UNITS_B, BP_UNITS_C, BP_WIN_DAY, BP_WIN_POS, BP_WINDOWS,
                                GROUPS, R, UGROUPS, codes, ndcg_from_scores)
from src.data import load_books, load_interactions
from src.features import (event_keys, first_author, normalize_publisher, parse_series, reader_group,
                          reverse_tie_blocks)
from src.split import leave_last_out

DAY = 86400
NG = 5  # 최근 등장 사이 간격 수와 사용자 끝 간격을 보는 권 수
TAU = 30  # 일 단위 exp 감쇠
POW_A, POW_B = 0.5, 100  # power law 감쇠 j^-a x exp(-j/b)
N_CLU = 400
RET_GAP = 10  # 복귀로 보는 공백(권 수)
LAMBDAS = (0.03, 0.1, 0.3)
STATS, WIN_POS, WIN_DAY, WINDOWS = BP_STATS, BP_WIN_POS, BP_WIN_DAY, BP_WINDOWS
UNITS_A, UNITS_B, UNITS_C = BP_UNITS_A, BP_UNITS_B, BP_UNITS_C
GAPS = [f"g{i}" for i in range(1, NG + 1)]
COLS = {g: GROUPS[g] for g in ("bpa", "bpb", "bpc", "bpd")}
MIN_AGG = {"gp": "min", "gb": "min", "gd": "min"}  # 한 책이 여러 key일 때(auth2) 경과는 가장 가까운 key로
OUT = R / "bpers"
_CACHE = {}


def char_key(series):
    """연도와 relaunch 수식어를 뗀 캐릭터 키."""
    s = re.sub(r"\b(19|20)\d\d\b|\ball new\b|\ball different\b|\buncanny\b|\bamazing\b", " ", series)
    return re.sub(r"\s+", " ", s).strip() or None


def clusters():
    """텍스트 embedding k-means 군집(C17의 군집 수). 처음 한 번 만들어 results/bpers/clu400.npy에 둔다."""
    p = OUT / f"clu{N_CLU}.npy"
    if p.exists():
        return np.load(p)
    from sklearn.cluster import KMeans

    emb = np.load(R / "text_emb/qwen06b.npy").astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    lab = KMeans(N_CLU, n_init=1, random_state=0).fit_predict(emb).astype(np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(p, lab)
    return lab


def unit_keys(bk):
    """묶음 단위마다 (book_id, key) 쌍과, 한 책에 key가 하나인 단위의 책별 key 배열(없으면 -1)."""
    name = bk.title.map(lambda t: (parse_series(t) or (None,))[0])
    single = {
        "ser": codes(name),
        "auth": codes(bk.author.map(first_author)),
        "pub": codes(bk.publisher.map(normalize_publisher)),
        # pandas 버전에 따라 시리즈가 없는 책이 None이나 NaN으로 나온다
        "ser0": codes(name.map(lambda x: x.split("|")[0] if isinstance(x, str) else None)),
        "clu": clusters(),
        "evt": codes(event_keys(bk)),
        "chr": codes(name.map(lambda x: char_key(x.split("|")[0]) if isinstance(x, str) else None)),
    }
    pairs = {u: pd.DataFrame({"book_id": np.flatnonzero(c >= 0), "key": c[c >= 0].astype(np.int64)})
             for u, c in single.items()}
    a2 = bk.author.astype(str).str.split("|").map(lambda x: x[1:]).explode().dropna()
    a2 = a2[a2 != ""]
    pairs["auth2"] = pd.DataFrame({"book_id": a2.index.to_numpy(), "key": codes(a2).astype(np.int64)})
    return pairs, single


def history(df, bk, k):
    """fold k 입력 이력(실제 순서)과 사용자 입력. j는 끝에서 몇 번째 책인지(1이 마지막), jb는 같은 시각 묶음을 한 칸으로 센 거리."""
    if k in _CACHE:
        return _CACHE[k]
    hist, _ = leave_last_out(df, k)
    h = reverse_tie_blocks(hist)[["user_id", "book_id", "ts"]].reset_index(drop=True)
    u, t = h.user_id.to_numpy(), h.ts.to_numpy()
    g = h.groupby("user_id", sort=False)
    h["j"] = g.cumcount(ascending=False).to_numpy() + 1
    blk = np.cumsum(np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])])
    h["jb"] = pd.Series(blk).groupby(u).transform("max").to_numpy() - blk + 1
    h["uts"] = g.ts.transform("max").to_numpy()
    rg = reader_group(hist, bk)
    last = h[h.j <= NG].sort_values(["user_id", "j"])
    d = pd.Series(-np.diff(last.ts.to_numpy()) / DAY)
    same = last.user_id.to_numpy()[1:] == last.user_id.to_numpy()[:-1]
    dg = d[same].groupby(last.user_id.to_numpy()[1:][same])
    uf = pd.DataFrame({"u_len": g.size(),
                       "u_group": pd.Series(pd.Categorical(rg, categories=UGROUPS).codes, index=rg.index),
                       "gmin": dg.min(), "gmed": dg.median()})
    _CACHE[k] = (h, hist, uf)
    return _CACHE[k]


def bundle_stats(h, pairs):
    """(user_id, key)마다 경과와 시기별 권 수, 감쇠 합, 연속 길이, 최근 NG번 등장 사이 간격(이력 위치)."""
    x = h.merge(pairs, on="book_id").sort_values(["user_id", "key", "j"]).reset_index(drop=True)
    age = (x.uts - x.ts).to_numpy() / DAY
    j = x.j.to_numpy().astype(np.float64)
    g = x.groupby(["user_id", "key"], sort=False)
    r = g.cumcount().to_numpy()
    cols = {"n": np.ones(len(x)), "dj": 1 / j, "dd": np.exp(-age / TAU), "dp": j ** -POW_A * np.exp(-j / POW_B),
            "run": (j == r + 1).astype(np.float64)}
    for w in WIN_POS:
        cols[f"n{w}"] = (j <= w).astype(np.float64)
    for w in WIN_DAY:
        cols[f"w{w}"] = (age <= w).astype(np.float64)
    s = pd.DataFrame(cols).assign(user_id=x.user_id, key=x.key).groupby(["user_id", "key"], sort=False).sum()
    first = g.agg(j=("j", "first"), jb=("jb", "min"), ts=("ts", "max"), uts=("uts", "first"))
    s["gp"] = first.j - 1
    s["gb"] = first.jb - 1
    s["gd"] = (first.uts - first.ts) / DAY
    gap = np.r_[np.nan, np.diff(j)]
    m = (r >= 1) & (r <= NG)
    gv = pd.DataFrame({"user_id": x.user_id.to_numpy()[m], "key": x.key.to_numpy()[m], "r": r[m], "g": gap[m]})
    gv = gv.pivot_table(index=["user_id", "key"], columns="r", values="g")
    gv.columns = [f"g{c}" for c in gv.columns]
    s = s.join(gv)
    for c in GAPS:
        if c not in s:
            s[c] = np.nan
    return s[STATS + GAPS].astype(np.float32)


def lookup(uid, book, pairs, stats, cols):
    """후보 (user_id, book)마다 그 책 묶음의 값. 한 책이 여러 key면 경과는 min, 나머지는 max로 합친다."""
    q = pd.DataFrame({"row": np.arange(len(uid)), "user_id": uid, "book_id": book}).merge(pairs, on="book_id")
    v = stats.reindex(pd.MultiIndex.from_arrays([q.user_id.to_numpy(), q.key.to_numpy()]))[cols]
    v.index = q.row.to_numpy()
    if q.row.duplicated().any():
        v = v.groupby(level=0).agg({c: MIN_AGG.get(c, "max") for c in cols})
    return v.reindex(np.arange(len(uid)))


def persist(df, bk, pairs, k, w, te):
    """fold k의 (user_id, key) 지속 확률. fold k+w 입력의 묶음 통계로 그 뒤 w권(끝에서 k번째부터 k+w-1번째, 모두 fold k
    입력 안) 안에 key 책이 있는지를 LightGBM 기본값으로 학습하고 te(fold k 통계)에 적용한다."""
    import lightgbm as lgb

    t = k + w
    pos = df.groupby("user_id").cumcount(ascending=False)
    nxt = df.loc[(pos >= k) & (pos <= t - 1), ["user_id", "book_id"]].merge(pairs, on="book_id")
    h, _, uf = history(df, bk, t)
    tr = bundle_stats(h, pairs)
    width = int(max(pairs.key.max(), 0)) + 1
    ids = tr.index.get_level_values(0).to_numpy(np.int64) * width + tr.index.get_level_values(1).to_numpy(np.int64)
    y = np.isin(ids, nxt.user_id.to_numpy(np.int64) * width + nxt.key.to_numpy(np.int64))

    def add_user(s, uf):
        s = s.copy()
        uidx = s.index.get_level_values(0)
        s["u_len"] = uf.u_len.reindex(uidx).to_numpy()
        s["u_group"] = uf.u_group.reindex(uidx).to_numpy()
        return s

    tr = add_user(tr, uf)
    model = lgb.LGBMClassifier(n_jobs=24, random_state=0, verbose=-1).fit(tr, y)
    te = add_user(te, history(df, bk, k)[2])
    print(f"  지속 GBDT fold{k} w{w}: 학습 fold{t} {len(tr):,}쌍, 양성 {y.mean():.4f}", flush=True)
    return pd.DataFrame({"p": model.predict_proba(te[tr.columns])[:, 1]}, index=te.index).astype(np.float32)


def returns(h, pairs):
    """묶음 쪽 복귀율과 사용자 복귀 성향. 같은 묶음 연속 등장 사이가 RET_GAP권 이상이면 복귀, 그런 공백이 있거나 마지막 등장 뒤
    RET_GAP권 이상 지났으면 떠난 것으로 보고 복귀 수 / 떠난 수를 묶음별, 사용자별로 낸다."""
    x = h.merge(pairs, on="book_id").sort_values(["user_id", "key", "j"])
    uu, kk, j = x.user_id.to_numpy(), x.key.to_numpy(), x.j.to_numpy()
    same = np.r_[False, (uu[1:] == uu[:-1]) & (kk[1:] == kk[:-1])]
    back = pd.Series(same & (np.r_[0, np.diff(j)] >= RET_GAP)).groupby([uu, kk]).any()
    first = pd.Series(j).groupby([uu, kk]).first()
    ret = pd.DataFrame({"back": back.astype(float), "left": (back | (first - 1 >= RET_GAP)).astype(float)})
    by_key, by_user = ret.groupby(level=1).sum(), ret.groupby(level=0).sum()
    return by_key.back / by_key.left.replace(0, np.nan), by_user.back / by_user.left.replace(0, np.nan)


def feat(out, k, df, bk, pairs, single):
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for g in COLS.values() for x in g if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    uid, book = users[c.u.to_numpy()], c.book.to_numpy()
    h, hist, uf = history(df, bk, k)
    stats = {u: bundle_stats(h, pairs[u]) for u in sorted({*UNITS_A, *UNITS_B, *UNITS_C})}
    new = {}
    for pre, units in (("ba", UNITS_A), ("bc", UNITS_C)):
        for u in units:
            v = lookup(uid, book, pairs[u], stats[u], STATS)
            for s in STATS:
                new[f"{pre}_{u}_{s}"] = v[s].to_numpy()
    # 시리즈 미독 권 수와 출간 일정(사용자 마지막 기록 기준)
    ser = single["ser"]
    ck = ser[book]
    n_cat = np.bincount(ser[ser >= 0], minlength=ser.max() + 1)
    new["ba_ser_unread"] = np.where(ck >= 0, n_cat[np.maximum(ck, 0)] - np.nan_to_num(new["ba_ser_n"]), np.nan)
    uts = h.groupby("user_id").ts.max().reindex(uid).to_numpy()
    latest = pd.Series(bk.pub_ts.to_numpy()).groupby(ser).max().reindex(ck).to_numpy()
    new["ba_ser_pubgap"] = np.where(ck >= 0, (latest - uts) / DAY, np.nan)
    bp = pd.DataFrame({"key": ser, "pts": bk.pub_ts.to_numpy()})
    cu = pd.DataFrame({"row": np.arange(len(c)), "key": ck, "uts": uts})
    cu = cu[cu.key >= 0].merge(bp[bp.key >= 0], on="key")
    hit = ((cu.pts > cu.uts) & (cu.pts <= cu.uts + WIN_DAY[-1] * DAY)).groupby(cu.row.to_numpy()).sum()
    new["ba_ser_pubnew"] = np.where(ck >= 0, hit.reindex(np.arange(len(c))).fillna(0).to_numpy(), np.nan)
    new["ba_u_gmin"] = uf.gmin.reindex(uid).to_numpy()
    new["ba_u_gmed"] = uf.gmed.reindex(uid).to_numpy()
    l2 = h[h.j <= 2]
    sv = pd.Series(ser[l2.book_id.to_numpy()], index=pd.MultiIndex.from_arrays([l2.user_id, l2.j])).unstack()
    gs = ((sv[1] == sv[2]) & (sv[1] >= 0)).astype(float).where(sv[2].notna())
    new["ba_u_gsame"] = gs.reindex(uid).to_numpy()
    # 지속 확률
    for u in UNITS_B:
        for w in WINDOWS:
            p = persist(df, bk, pairs[u], k, w, stats[u])
            new[f"bb_{u}_p{w}"] = lookup(uid, book, pairs[u], p, ["p"]).p.to_numpy()
    new["bb_ser_p1_unread"] = new["bb_ser_p1"] * new["ba_ser_unread"]
    # 복귀율
    for u in ("ser", "auth"):
        key_rate, user_rate = returns(h, pairs[u])
        kb = single[u][book]
        new[f"bd_{u}_ret"] = np.where(kb >= 0, key_rate.reindex(kb).to_numpy(), np.nan)
        new[f"bd_u_{u}_ret"] = user_rate.reindex(uid).to_numpy()
    for n, v in new.items():
        c[n] = np.asarray(v, dtype=np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label.to_numpy() == 1
    print(f"fold{k} bpers 끝, 열 {c.shape[1]}개. 정답/전체 평균: "
          + ", ".join(f"{n} {np.nanmean(c[n].to_numpy()[lab]):.3f}/{np.nanmean(c[n].to_numpy()):.3f}"
                      for n in ("ba_ser_gp", "ba_auth_gd", "bb_ser_p1", "bb_auth_p1", "bd_ser_ret")), flush=True)


def blendcheck(out):
    """fold1에서 기준 blend 점수에 묶음 지속 확률을 λ 가중으로 더한 NDCG@20 차이(기록만 한다)."""
    c = pd.read_pickle(out / "cand1.pkl")
    n = len(np.load(out / "y1.npz")["users"])
    base = ndcg_from_scores(c, c.blend.to_numpy(), n).mean()
    lines = [f"기준 blend fold1 {base:.4f}"]
    for col in COLS["bpb"][:-1]:
        p = np.nan_to_num(c[col].to_numpy())
        lines.append(f"{col}: " + ", ".join(
            f"λ {lam} {ndcg_from_scores(c, c.blend.to_numpy() + lam * p, n).mean() - base:+.4f}" for lam in LAMBDAS))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blendcheck.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "feat":
        df = load_interactions()
        bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
        pairs, single = unit_keys(bk)
        for k in map(int, os.environ.get("FOLDS", "012346")):
            feat(out, k, df, bk, pairs, single)
    elif cmd == "blendcheck":
        blendcheck(out)
