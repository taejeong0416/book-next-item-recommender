"""출간 시점과 읽는 방향 열을 신경망 입력에 더한다. 열은 디스크에 쓰지 않고 후보 표를 읽을 때 계산한다.

서버: python -u -m experiments.domnn fit results/rerank3 [miss]       (GPU. 이름 plrdom, miss면 결측 표시 열도 더한 plrdommiss)
      GAPF=alp14l100 python -u -m experiments.domnn judge results/rerank3 out.json [miss]   (열을 더한 판과 더하지 않은 판을 짝짓는다)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import plrmiss as M
from src.data import load_books, load_interactions
from src.features import DAY, date_only, event_keys, first_author, parse_series, reverse_tie_blocks
from src.split import leave_last_out

P, raw = M.P, M.base
WEEK = 7 * DAY
RECENT = 20
NAMES = ("ser_days ser_rel ser_pubgap aut_days aut_rel aut_last aut_share fmt_last fmt_share page_ratio img_age img_after last_mid mid_share "
         "new_share age_mean ser_lag aut_lag fr_days fr_rel ser_backlog "
         "tie_run vol_diff ser_dir dir_match aut_unread next_vol "
         "pop13 pop52 pop52_rank up_age pub_age gid_last gid_min5 rel90").split()
stat = []


def last_at(key, val):
    """key마다 마지막 행의 val. 행은 사용자 안에서 시간 순서다"""
    o = np.argsort(key, kind="stable")
    k, v = key[o], val[o]
    m = np.r_[k[1:] != k[:-1], True]
    return k[m], v[m]


def mean_at(key, val):
    k, i = np.unique(key, return_inverse=True)
    return k, np.bincount(i, weights=val) / np.bincount(i)


def look(tab, q, fill=np.nan):
    k, v = tab
    p = np.minimum(np.searchsorted(k, q), len(k) - 1)
    return np.where(k[p] == q, v[p], fill)


def codes(x):
    return pd.factorize(x, use_na_sentinel=True)[0].astype(np.int64)


def dom(src, k, u, b):
    """fold k 입력 이력만으로 만든 후보 행(u, b)의 열"""
    users = np.load(src / f"y{k}.npz")["users"]
    n = len(users)
    hist, _ = leave_last_out(load_interactions(), k)
    h = reverse_tie_blocks(hist)
    hu = pd.Series(np.arange(n), index=users).reindex(h.user_id).to_numpy()
    keep = ~np.isnan(hu)
    hu, hi, ht = hu[keep].astype(np.int64), h.book_id.to_numpy()[keep].astype(np.int64), h.ts.to_numpy()[keep].astype(np.float64)
    ends = np.r_[np.flatnonzero(hu[1:] != hu[:-1]), len(hu) - 1]
    recent = ends[np.searchsorted(ends, np.arange(len(hu)))] - np.arange(len(hu)) < RECENT
    last, tl = np.zeros(n, np.int64), np.full(n, np.nan)
    last[hu[ends]], tl[hu[ends]] = hi[ends], ht[ends]

    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pub = bk.pub_ts.to_numpy(np.float64)
    m = bk.image_url.str.extract(r"/books/(\d+)[a-z]/(\d+)\.")
    up, gid = (pd.to_numeric(m[i]).to_numpy(np.float64) for i in (0, 1))
    aut = codes(bk.author.map(first_author))
    ps = [parse_series(t) for t in bk.title]
    ser, vol = codes(pd.Series([p[0] if p else None for p in ps])), np.array([p[1] if p else np.nan for p in ps])
    fr = codes(event_keys(bk))
    pg = bk.num_page.to_numpy(np.float64)
    fmt = np.where(np.isnan(pg), 0, np.where(pg <= 48, 1, np.where(pg < 300, 2, 3))).astype(np.int64)
    page = np.log(pg)
    na, ns, nf = aut.max() + 1, ser.max() + 1, fr.max() + 1

    lo = min(np.nanmin(pub), ht.min(), np.nanmin(up))
    span = max(np.nanmax(pub), ht.max(), np.nanmax(up)) - lo + 1

    def rank(code, t):
        """(code, t) 조합의 정렬 값"""
        return code * span + (t - lo)

    def group(code, ok=True):
        """사용자와 code마다 마지막으로 읽은 시각"""
        w = (code[hi] >= 0) & ok
        return last_at(hu[w] * (code.max() + 1) + code[hi[w]], ht[w])

    def ask(tab, code, fill=np.nan):
        return np.where(code[b] >= 0, look(tab, u * (code.max() + 1) + np.maximum(code[b], 0), fill), np.nan)

    x = {}
    t_ser, t_aut, t_fr = ask(group(ser), ser), ask(group(aut), aut), ask(group(fr), fr)
    x["ser_days"], x["aut_days"], x["fr_days"] = ((tl[u] - t) / DAY for t in (t_ser, t_aut, t_fr))

    def after(a, t):
        return np.where(np.isnan(a) | np.isnan(t), np.nan, a > t)

    x["ser_rel"], x["aut_rel"], x["fr_rel"] = after(pub[b], t_ser), after(pub[b], t_aut), after(pub[b], t_fr)
    x["ser_pubgap"] = (pub[b] - t_ser) / DAY
    x["aut_last"] = (aut[b] == aut[last[u]]).astype(float)
    n20 = np.bincount(hu[recent], minlength=n).astype(float)
    kc = np.unique(hu[recent] * na + aut[hi[recent]], return_counts=True)
    x["aut_share"] = look((kc[0], kc[1].astype(float)), u * na + aut[b], 0) / np.maximum(n20[u], 1)
    f = recent & (fmt[hi] > 0)
    nfm = np.bincount(hu[f], minlength=n).astype(float)
    kf = np.unique(hu[f] * 4 + fmt[hi[f]], return_counts=True)
    x["fmt_last"] = np.where((fmt[b] > 0) & (fmt[last[u]] > 0), fmt[b] == fmt[last[u]], np.nan)
    x["fmt_share"] = np.where((fmt[b] > 0) & (nfm[u] > 0), look((kf[0], kf[1].astype(float)), u * 4 + fmt[b], 0) / np.maximum(nfm[u], 1), np.nan)
    x["page_ratio"] = np.where(nfm[u] > 0, page[b] - (np.bincount(hu[f], weights=page[hi[f]], minlength=n) / np.maximum(nfm, 1))[u], np.nan)
    x["img_age"] = (tl[u] - up[b]) / DAY
    x["img_after"] = after(up[b], t_ser)
    mid = date_only(ht).astype(float)
    lm = np.full(n, np.nan)
    lm[hu[ends]] = mid[ends]
    x["last_mid"] = lm[u]
    x["mid_share"] = (np.bincount(hu[recent], weights=mid[recent], minlength=n) / np.maximum(n20, 1))[u]

    # 출간일부터 읽은 날까지의 시차
    age = (ht - pub[hi]) / DAY
    ok = ~np.isnan(age)
    lag = np.log1p(np.maximum(age, 0))
    w = recent & ok
    nw = np.bincount(hu[w], minlength=n).astype(float)
    x["new_share"] = np.where(nw[u] > 0, (np.bincount(hu[w], weights=(age[w] >= -30) & (age[w] <= 90), minlength=n) / np.maximum(nw, 1))[u], np.nan)
    x["age_mean"] = np.where(nw[u] > 0, (np.bincount(hu[w], weights=lag[w], minlength=n) / np.maximum(nw, 1))[u], np.nan)
    for name, code in (("ser_lag", ser), ("aut_lag", aut)):
        v = ok & (code[hi] >= 0)
        x[name] = ask(mean_at(hu[v] * (code.max() + 1) + code[hi[v]], lag[v]), code)

    # 시리즈를 마지막으로 읽은 뒤 사용자 마지막 시각까지 나온 같은 시리즈 책 수
    s = (ser >= 0) & ~np.isnan(pub)
    sk = np.sort(rank(ser[s], pub[s]))
    c = np.maximum(ser[b], 0)
    x["ser_backlog"] = np.where(np.isnan(t_ser), np.nan, np.searchsorted(sk, rank(c, np.maximum(tl[u], t_ser)), "right") - np.searchsorted(sk, rank(c, np.nan_to_num(t_ser, nan=lo)), "right"))

    # 마지막 시각이 같은 묶음의 길이
    new = np.flatnonzero(np.r_[True, (hu[1:] != hu[:-1]) | (ht[1:] != ht[:-1])])
    tie = np.zeros(n)
    tie[hu[ends]] = np.log1p(ends - new[np.searchsorted(new, ends, "right") - 1] + 1)
    x["tie_run"] = tie[u]

    # 직전에 읽은 시리즈 권의 방향과 후보 권의 방향
    v = np.flatnonzero((ser[hi] >= 0) & ~np.isnan(vol[hi]))
    key = hu[v] * ns + ser[hi[v]]
    o = np.argsort(key, kind="stable")
    ks, vs = key[o], vol[hi[v]][o]
    q = np.arange(n) * ns + np.maximum(ser[last], 0)
    p = np.searchsorted(ks, q, "right") - 1
    prev = (p >= 1) & (ks[np.maximum(p - 1, 0)] == q) & (ks[np.maximum(p, 0)] == q) & (ser[last] >= 0) & ~np.isnan(vol[last])
    d = np.where(prev, np.sign(vol[last] - vs[np.maximum(p - 1, 0)]), np.nan)
    same = (ser[b] >= 0) & (ser[b] == ser[last[u]])
    x["vol_diff"] = np.where(same, vol[b] - vol[last[u]], np.nan)
    x["ser_dir"] = d[u]
    x["dir_match"] = np.where(np.isnan(x["vol_diff"]) | np.isnan(d[u]), np.nan, np.sign(x["vol_diff"]) == d[u])

    # 직전 저자의 안 읽은 책 수와 직전 시리즈의 다음 권
    s = ~np.isnan(pub)
    ak = np.sort(rank(aut[s], pub[s]))
    n_pub = np.searchsorted(ak, rank(aut[last], tl), "right") - np.searchsorted(ak, rank(aut[last], np.full(n, lo)), "left")
    # 출간일이 있는 책끼리 센다
    w = pub[hi] <= tl[hu]
    kr = np.unique(hu[w] * na + aut[hi[w]], return_counts=True)
    read = look((kr[0], kr[1].astype(float)), np.arange(n) * na + aut[last], 0)
    x["aut_unread"] = np.log1p(np.maximum(n_pub - read, 0))[u]
    s = (ser >= 0) & ~np.isnan(vol)
    top = pd.Series(vol[s]).groupby(ser[s]).max()
    first = pd.Series(pub[s]).groupby([ser[s], vol[s]]).min()
    nxt = first.reindex(pd.MultiIndex.from_arrays([ser[last], vol[last] + 1])).to_numpy()
    nv = np.where(np.isnan(nxt), np.nan, nxt <= tl)
    nv = np.where(vol[last] >= top.reindex(ser[last]).to_numpy(), -1.0, nv)
    x["next_vol"] = np.where((ser[last] >= 0) & ~np.isnan(vol[last]), nv, np.nan)[u]

    # 사용자 마지막 시각 뒤의 인기, 표지 시각, 직전 책과의 Goodreads ID 차(GBDT에서 뺀 tpop)와 마지막 90일 상대 인기
    all_t = np.sort(ht)
    bs = np.sort(rank(hi, ht))
    now = rank(b, tl[u])
    for wk in (13, 52):
        # 구간 끝이 기록 범위를 넘으면 옆 책의 기록까지 세지 않게 자른다
        x[f"pop{wk}"] = np.searchsorted(bs, rank(b, np.minimum(tl[u] + wk * WEEK, lo + span - 1)), "right") - np.searchsorted(bs, now, "right")
    x["pop52_rank"] = pd.Series(x["pop52"]).groupby(u).rank(ascending=False, method="min").to_numpy()
    x["up_age"] = (up[b] - lo) / DAY
    x["pub_age"] = (tl[u] - np.where(np.isnan(pub), up, pub)[b]) / DAY
    near = np.full((n, 5), -1)
    for j in range(5):
        i = ends - j
        good = (i >= 0) & (hu[np.maximum(i, 0)] == hu[ends])
        near[hu[ends[good]], j] = hi[i[good]]
    g = np.stack([np.where(near[u, j] >= 0, np.abs(gid[b] - gid[np.maximum(near[u, j], 0)]), np.nan) for j in range(5)], 1)
    x["gid_last"] = g[:, 0]
    with np.errstate(all="ignore"):
        x["gid_min5"] = np.where(np.isnan(g).all(1), np.nan, np.nanmin(g, 1))
    win = np.searchsorted(bs, now, "right") - np.searchsorted(bs, rank(b, np.maximum(tl[u] - 90 * DAY, lo)), "left")
    tot = np.searchsorted(all_t, tl[u], "right") - np.searchsorted(all_t, tl[u] - 90 * DAY, "left")
    cnt = np.bincount(hi, minlength=len(bk)).astype(float)
    x["rel90"] = (win / np.maximum(tot, 1)) / np.maximum(cnt[b] / len(hi), 1 / len(hi))
    return np.stack([x[c] for c in NAMES], 1).astype(np.float32)


def load(src, k, *args, **kw):
    """plrnn.load의 입력 뒤에 열을 붙인다. 첫 fold의 평균과 표준편차로 표준화한다"""
    d = raw(src, k, *args, **kw)
    v = dom(src, k, d["u"], d["book"]).astype(np.float64)
    v = np.where(np.isfinite(v), np.sign(v) * np.log1p(np.abs(v)), np.nan)
    if not stat:
        stat.extend((np.nan_to_num(np.nanmean(v, 0)), np.nan_to_num(np.nanstd(v, 0)) + 1e-6))
    v = np.clip((v - stat[0]) / stat[1], -P.CLIP, P.CLIP).astype(np.float16)
    print(f"fold{k} 새 열 {v.shape[1]}개, 결측 비율 " + ", ".join(f"{a} {b:.2f}" for a, b in zip(NAMES, np.isnan(v).mean(0))), flush=True)
    d["x"] = np.concatenate([d["x"], v], 1)
    return d


def fit(src):
    if "miss" in sys.argv:
        # 결측 표시 열은 새 열까지 합친 입력에서 만든다
        M.base, P.load = load, M.load
    else:
        P.load = load
    P.fit(src, arch="dommiss" if "miss" in sys.argv else "dom")


def judge(src):
    M.PAIRS = (("plrdommiss", "plrmiss"),) if "miss" in sys.argv else (("plrdom", "plr"),)
    M.judge(src)


if __name__ == "__main__":
    {"fit": fit, "judge": judge}[sys.argv[1]](Path(sys.argv[2]))
