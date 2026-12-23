"""여러 실험이 같이 쓰는 도서 신호 함수."""
import re

import numpy as np
import pandas as pd


# 시리즈 파서 
def norm(s):
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return re.sub(r"^the ", "", s)

P_PAREN = re.compile(r"^(.*?),?\s*#\s*(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?")
P_VOL = re.compile(r"^(.*?)[,:]?\s*\b(?:vol\.?|volume|book|tome)\s*#?\s*(\d+)\b", re.I)
P_ISSUE = re.compile(r"^(.*?)\s*#\s*(\d+)\b")
P_TAIL = re.compile(r"^(.*?)[,]?\s+(\d{1,3})\s*$")


def parse_series(title):
    m = re.search(r"\(([^()]*)\)\s*$", title)
    if m and "#" in m.group(1):
        seg = m.group(1).split(";")[0].strip()
        mm = P_PAREN.match(seg)
        if mm and mm.group(1).strip():
            return norm(mm.group(1)) + "|v", float(mm.group(2))
    base = re.sub(r"\s*\([^()]*\)\s*$", "", title)
    for kind, pat in (("v", P_VOL), ("i", P_ISSUE), ("v", P_TAIL)):
        mm = pat.match(base)
        if mm and mm.group(1).strip():
            return norm(mm.group(1)) + "|" + kind, float(mm.group(2))
    return None


# 출판사 계열
MANGA = r"viz|yen press|kodansha|tokyopop|shueisha|shogakukan|hakusensha|seven seas|digital manga|vertical|dark horse manga|del rey|elex|ji ying|jiang tan|square enix|kadokawa|akita|futabasha|cmx|glenat|kana|pika|planet manga|panini manga|carlsen"
US = r"marvel|dc comics|^dc$|image|vertigo|idw|dark horse|boom|dynamite|oni press|fantagraphics|top shelf|first second|drawn and quarterly|wildstorm|valiant|titan|archie|aftershock|avatar"
EURO = r"delcourt|dargaud|norma|casterman|dupuis|lombard|soleil|glénat|humanoids|bonelli"


def pub_group(p):
    if not isinstance(p, str):
        return "unknown"
    p = p.lower()
    for g, pat in (("manga", MANGA), ("us", US), ("euro", EURO)):
        if re.search(pat, p):
            return g
    return "other"


# 출판사 표기 통합: 같은 회사의 표기 차이와 일본 출판사의 병음 표기
PUB_ALIAS = [
    ("marvel", r"^marvel"), ("dc comics", r"^dc\b|^dc comics"), ("viz", r"^viz\b"),
    ("dark horse", r"^dark horse"), ("image", r"^image\b"), ("idw", r"^idw\b"),
    ("tokyopop", r"tokyopop"), ("boom", r"^boom\b"), ("kodansha", r"kodansha|jiang tan she"),
    ("shueisha", r"shueisha|ji ying she"), ("shogakukan", r"shogakukan|xiao xue guan"),
    ("hakusensha", r"hakusensha|bai quan she"), ("graphix", r"graphix"),
]
PUB_SUFFIX = r"\b(comics?|books?|publishing|publications?|press|entertainment|media|llc|inc|ltd|group|studios?|company|co)\b"


def normalize_publisher(p):
    if not isinstance(p, str):
        return None
    s = p.lower().replace("&", " and ").replace("+", " and ")
    for name, pat in PUB_ALIAS:
        if re.search(pat, s):
            return name
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(PUB_SUFFIX, " ", s)
    return re.sub(r"\s+", " ", s).strip() or None


FORMAT_SET = r"omnibus|compendium|complete collection|absolute|deluxe|3-in-1|box set"


def book_format(books):
    """issue, volume, collection, unknown. books는 load_books(clean=True) 결과.

    판형 기준으로 나눈다.
    """
    kind = books["title"].map(lambda t: (parse_series(t) or ("|",))[0].split("|")[-1])
    pages = books["num_page"]
    out = pd.Series("unknown", index=books.index)
    out[(kind == "v") | pages.between(49, 399)] = "volume"
    out[(kind == "i") | (pages <= 48)] = "issue"
    out[books["title"].str.contains(FORMAT_SET, case=False) | (pages >= 400)] = "collection"
    return out


def reader_group(hist, books):
    """이력 책의 과반을 차지하는 출판사 계열(manga, us, euro, other, unknown). 과반이 없으면 mixed."""
    pg = books["publisher"].map(pub_group)
    share = pd.crosstab(hist["user_id"], hist["book_id"].map(pg), normalize="index")
    return share.idxmax(axis=1).where(share.max(axis=1) > 0.5, "mixed")


def transition_table(hist, top=100):
    """a 다음 b로 넘어간 횟수 순 이웃(동점은 전체 인기도 순)과 전체 인기도 순 book_id."""
    vc = hist["book_id"].value_counts()
    u = hist["user_id"].to_numpy()
    b = hist["book_id"].to_numpy()
    same = u[1:] == u[:-1]
    pairs = pd.DataFrame({"a": b[:-1][same], "b": b[1:][same]})
    cnt = pairs.value_counts().rename("n").reset_index()
    cnt = cnt.assign(p=cnt["b"].map(vc)).sort_values(["a", "n", "p"], ascending=[True, False, False])
    nbrs = cnt.groupby("a")["b"].apply(lambda s: s.to_numpy()[:top])
    return nbrs, vc.index.to_numpy()


LANG_PUB = {
    "id": r"elex|gramedia|m&c|level comics|koloni|acolyte",
    "zh": r"ji ying|jiang tan|bai quan|xiao xue guan|tong li|da ran|qing wen|sharp point|东立|尖端",
    "fr": r"delcourt|dargaud|casterman|dupuis|lombard|soleil|glénat|glenat|kana|pika|ki-oon|kurokawa|futuropolis|gallimard|les humanoïdes|rue de sèvres",
    "es": r"norma|planeta|ivrea|panini españa|ecc|astiberri|ediciones|editorial",
    "de": r"carlsen|egmont|tokyopop gmbh|reprodukt|panini comics deutschland",
    "it": r"star comics|planet manga|bonelli|rizzoli lizard|j-pop|bao publishing",
    "pt": r"jbc|panini brasil|conrad|devir|companhia das letras",
}


def lang_of(title, pub):
    if re.search(r"[぀-ヿ一-鿿가-힯]", title or ""):
        return "cjk"
    p = (pub or "").lower()
    for k, pat in LANG_PUB.items():
        if re.search(pat, p):
            return k
    return "en"


def first_author(a):
    return str(a).split("|")[0]


# 제목 줄기에서 뗄 권 표기 단어(제목 줄기 키)
STEM_WORDS = re.compile(r"\b(vol|volume|book|tome|part|issue|no|chapter|omnibus|edition|deluxe|collection)\b\.?", re.I)


def stem_key(title):
    """regex 키가 빈 책을 채울 제목 줄기 키. 끝 괄호, 숫자, 권 표기 단어를 떼고 norm한 뒤 regex 키와 같은 `|v`를 붙인다.
    줄기가 비면 None"""
    s = re.sub(r"\s*\([^()]*\)\s*$", "", title)
    s = STEM_WORDS.sub(" ", re.sub(r"[#\d]+", " ", s))
    s = norm(s)
    return s + "|v" if s else None


# 권 번호 구간 경계(1, 2, 3-5, 6-10, 11 이상). 근거 없이 정한 값
VOL_EDGES = (1.5, 2.5, 5.5, 10.5)


def book_attr_table(books, keys=None, vols=None, extra=()):
    """book_id 순서의 attribute 번호 표 (책 수, 4): 시리즈 키, 권 번호 구간, 첫 저자, 통합 출판사.
    번호는 1부터이고 0은 없음이다. keys와 vols를 주면 그 시리즈 키와 권 번호를 쓰고(LLM 키로 채운 것),
    없으면 제목 regex 키(parse_series)를 쓴다. extra(book_id 순서 값 배열, 결측은 None)를 주면 열로 더한다."""
    if keys is None:
        ps = [parse_series(t) for t in books["title"]]
        keys = np.array([x[0] if x else None for x in ps], dtype=object)
        vols = np.array([x[1] if x else np.nan for x in ps], dtype=float)
    vols = np.asarray(vols, dtype=float)
    cols = []
    for v in (pd.Series(keys, dtype=object), books["author"].map(first_author).where(books["author"].notna()),
              books["publisher"].map(normalize_publisher)):
        codes, _ = pd.factorize(v)
        cols.append(codes + 1)  # 결측은 -1이라 0이 된다
    vb = np.where(np.isnan(vols), 0, np.digitize(np.nan_to_num(vols), VOL_EDGES) + 1)
    more = [pd.factorize(pd.Series(v, dtype=object))[0] + 1 for v in extra]
    return np.stack([cols[0], vb, cols[1], cols[2], *more], axis=1).astype(np.int64)


def author_index(books, vc, top=100):
    """book_id별 첫 저자와, 첫 저자별 학습 기간 등장이 많은 순 책 top권(저자 후보)."""
    fa = books["author"].map(first_author)
    g = (pd.DataFrame({"a": fa, "n": vc.reindex(books.index, fill_value=0)})
         .query("n > 0").sort_values("n", ascending=False).groupby("a"))
    return fa, {a: x.index.to_numpy()[:top] for a, x in g}


def author_candidates(seq, fa, a_books, per=20):
    """실제 순서 이력 seq의 끝에서 20권 각 책의 첫 저자 인기 책 per권."""
    out = set()
    for b in seq[-20:]:
        out.update(a_books.get(fa[b], ())[:per])
    return out


def event_keys(books):
    """콜론 앞 접두어 중 책 3권 이상, 시리즈 키 2개 이상인 것."""
    base = books["title"].str.replace(r"\s*\([^()]*\)\s*$", "", regex=True)
    pre = base.str.extract(r"^([^:]{3,40}):")[0].str.strip().str.lower()
    ser = books["title"].map(lambda t: (parse_series(t) or (None,))[0])
    d = pd.DataFrame({"pre": pre, "ser": ser}).dropna(subset=["pre"])
    stat = d.groupby("pre").agg(n=("ser", "size"), k=("ser", "nunique"))
    ok = set(stat[(stat.n >= 3) & (stat.k >= 2)].index)
    return pre.where(pre.isin(ok))


def date_only(ts):
    """날짜만 있는 기록(현지 자정, UTC offset -0700 또는 -0800)."""
    h = ts % 86400
    return (h == 7 * 3600) | (h == 8 * 3600)


def reverse_tie_blocks(df):
    """사용자별 같은 시각 묶음 안의 행 순서를 뒤집는다. 묶음 안 파일 순서는 실제 순서의 역순에 가깝다."""
    u, t = df["user_id"].to_numpy(), df["ts"].to_numpy()
    new = np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])]
    order = np.lexsort((-np.arange(len(df)), np.cumsum(new)))
    return df.iloc[order]


def tie_size_bin(n):
    return np.select([n >= 5, n >= 2], ["5+", "2-4"], "1")


def same_time_rate(hist):
    """직전 기록의 날짜 형태와 묶음 크기별로 다음 기록이 같은 시각일 비율. hist의 연속 행만으로 센다."""
    u, t = hist["user_id"].to_numpy(), hist["ts"].to_numpy()
    new = np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])]
    blk = np.cumsum(new)
    size_so_far = pd.Series(1, index=hist.index).groupby(blk).cumsum().to_numpy()
    nxt = u[1:] == u[:-1]
    key = pd.DataFrame({"날짜만": date_only(t[:-1])[nxt], "묶음": tie_size_bin(size_so_far[:-1])[nxt],
                        "같은 시각": (t[1:] == t[:-1])[nxt]})
    return key.groupby(["날짜만", "묶음"])["같은 시각"].mean()


def prob_table(a, b, vc, top=100, w=None):
    """a 다음 b의 조건부 비율 상위 top개. w는 쌍별 가중(없으면 1). 동점은 전체 인기도 순."""
    d = pd.DataFrame({"a": a, "b": b, "n": 1.0 if w is None else w})
    cnt = d.groupby(["a", "b"], sort=False)["n"].sum().reset_index()
    cnt["p"] = cnt["n"] / cnt.groupby("a")["n"].transform("sum")
    cnt = cnt.assign(pop=cnt["b"].map(vc)).sort_values(["a", "p", "pop"], ascending=[True, False, False])
    return {k: (v["b"].to_numpy()[:top], v["p"].to_numpy()[:top]) for k, v in cnt.groupby("a")}


def seq_pairs(h, same_block=None, with_user=False):
    """사용자별 연속 행 쌍. same_block이 True면 같은 시각 쌍만, False면 다른 시각 쌍만. with_user면 쌍의 user_id도 낸다."""
    u, t, b = h["user_id"].to_numpy(), h["ts"].to_numpy(), h["book_id"].to_numpy()
    m = u[1:] == u[:-1]
    if same_block is not None:
        m &= (t[1:] == t[:-1]) == same_block
    return (b[:-1][m], b[1:][m], u[1:][m]) if with_user else (b[:-1][m], b[1:][m])


def same_time_prob(hist, users):
    """사용자별 정답이 직전 기록과 같은 시각일 확률(직전 기록 날짜 형태와 묶음 크기별 비율)과 그 비율표."""
    rate = same_time_rate(hist)
    g = hist.groupby("user_id")
    last_ts = g["ts"].last()
    blk = pd.Series(hist["ts"].to_numpy() == hist["user_id"].map(last_ts).to_numpy()).groupby(hist["user_id"].to_numpy()).sum()
    p = rate.reindex(pd.MultiIndex.from_arrays(
        [date_only(last_ts.reindex(users).to_numpy()), tie_size_bin(blk.reindex(users).to_numpy())])).to_numpy()
    return p, rate


def user_seqs(h):
    """h의 행 순서를 유지한 사용자별 book_id 배열."""
    u, b = h["user_id"].to_numpy(), h["book_id"].to_numpy()
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    return dict(zip(u[start], np.split(b, start[1:])))


def series_index(books, vc):
    """book_id별 (시리즈 키, 권), 키별 정수 권 -> 판본 중 학습 기간 등장이 가장 많은 book_id."""
    parsed = {b: ps for b, t in zip(books.index, books["title"]) if (ps := parse_series(t))}
    best = {}
    for b, (k, v) in parsed.items():
        if v != int(v):
            continue
        cur = best.setdefault(k, {}).get(int(v))
        if cur is None or vc.get(b, 0) > vc.get(cur, 0):
            best[k][int(v)] = b
    return parsed, best


def series_candidates(seq, parsed, best):
    """실제 순서 이력 seq(오래된 것부터)의 시리즈별 후보. (book_id, 종류, j) 목록이고 j는 그 시리즈를 마지막으로 읽은 위치(끝이 1)다.

    종류: next(최대 권 + 1), gap(1부터 최대 권 - 1 사이 안 읽은 권), skip(최대 권 + 2, 최대 권 + 1이 catalog에 있을 때).
    """
    info = {}
    n = len(seq)
    for i, b in enumerate(seq):
        ps = parsed.get(b)
        if ps:
            k, v = ps
            d = info.setdefault(k, [0, set(), 0])
            d[0] = max(d[0], v)
            d[1].add(v)
            d[2] = n - i
    out = []
    for k, (m, read, j) in info.items():
        vols = best.get(k, {})
        m = int(m)
        if m + 1 in vols:
            out.append((vols[m + 1], "next", j))
            if m + 2 in vols:
                out.append((vols[m + 2], "skip", j))
        for v in range(1, m):
            if v not in read and v in vols:
                out.append((vols[v], "gap", j))
    return out


def mixed_transition(hist, users, weights=(1.0,), user_weight=None, nxt=None):
    """같은 시각 섞기에 최근 여러 권 출발점을 더한 transition 점수.

    1번째 출발점은 실제 순서 다음 책 표(실제 마지막 책)와 같은 묶음 표(파일 마지막 행)를
    같은 시각 비율 p로 섞고, j번째(j >= 2)는 실제 순서로 끝에서 j번째 책의 다음 책 표에 weights[j-1]을 곱해 더한다.
    user_weight가 있으면 사용자의 이력 길이 n을 받아 그 사용자 쌍 하나의 가중을 내는 함수로 표를 센다.
    nxt가 있으면 실제 순서 다음 책 표 대신 쓴다.
    반환: users 순서의 (정렬된 후보 배열, 점수 배열) 목록, 전체 인기도 순 book_id, 같은 시각 비율표.
    """
    vc = hist["book_id"].value_counts()
    real = reverse_tie_blocks(hist)
    hist_len = hist["user_id"].value_counts()

    def table(h, same_block=None):
        a, b, u = seq_pairs(h, same_block, with_user=True)
        if user_weight is None:
            return prob_table(a, b, vc)
        return prob_table(a, b, vc, w=user_weight(pd.Series(u).map(hist_len).to_numpy()))

    if nxt is None:
        nxt = table(real)
    same = table(hist, same_block=True)
    p, rate = same_time_prob(hist, users)
    file_last = hist.groupby("user_id")["book_id"].last()
    D = len(weights)
    ru, rb = real["user_id"].to_numpy(), real["book_id"].to_numpy()
    start = np.r_[0, np.flatnonzero(ru[1:] != ru[:-1]) + 1]
    real_tail = {x: s[-D:][::-1] for x, s in zip(ru[start], np.split(rb, start[1:]))}
    none = (np.array([], dtype=np.int64), np.array([]))

    out = []
    for i, u in enumerate(users):
        tail = real_tail[u]
        parts = [(nxt.get(tail[0], none), weights[0] * (1 - p[i])), (same.get(file_last[u], none), weights[0] * p[i])]
        parts += [(nxt.get(a, none), w) for a, w in zip(tail[1:], weights[1:])]
        score = {}
        for (bs, ps), w in parts:
            for b, q in zip(bs, ps):
                score[b] = score.get(b, 0.0) + w * q
        ranked = sorted(score, key=lambda b: (-score[b], -vc.get(b, 0)))
        out.append((np.array(ranked, dtype=np.int64), np.array([score[b] for b in ranked])))
    return out, vc.index.to_numpy(), rate


def two_hop_scores(hist, users, gamma=0.3, first=None):
    """two_hop_transition의 자르기 전 점수. users 순서로 {book_id: 점수}(본 책 포함)를 하나씩 내는 generator와 전체 인기도 순 book_id."""
    scored, pop, _ = mixed_transition(hist, users, tuple(1 / (j + 1) for j in range(20)), nxt=first)
    vc = hist["book_id"].value_counts()
    nxt = prob_table(*seq_pairs(reverse_tie_blocks(hist)), vc)
    none = (np.array([], dtype=np.int64), np.array([]))

    def gen():
        for r, sc in scored:
            tot = dict(zip(r, sc))
            for b, q in zip(r[:20], sc[:20]):
                bs, ps = nxt.get(b, none)
                for c, p in zip(bs, ps):
                    tot[c] = tot.get(c, 0.0) + gamma * q * p
            yield tot
    return gen(), pop


def two_hop_transition(hist, users, gamma=0.3, top=100, first=None):
    """2-hop transition: mixed_transition(끝에서 20권 1/j) 상위 20개 책 b에서 다음 책 표를 한 번 더 따라가 γ x s(b) x P(c|b)를 더한다.

    first가 있으면 첫 단계에서 실제 순서 다음 책 표 대신 쓰고, 2-hop은 그대로 다음 책 표를 따라간다.
    반환: 본 책을 뺀 상위 top개 후보(users x top, 빈 칸 -1)와 점수, 전체 인기도 순 book_id.
    """
    seen = hist.groupby("user_id")["book_id"].agg(set)
    vc = hist["book_id"].value_counts()
    tots, pop = two_hop_scores(hist, users, gamma, first)
    top_b = np.full((len(users), top), -1, dtype=np.int64)
    top_s = np.zeros((len(users), top), dtype=np.float32)
    for i, (u, tot) in enumerate(zip(users, tots)):
        ranked = [b for b in sorted(tot, key=lambda b: (-tot[b], -vc.get(b, 0))) if b not in seen[u]][:top]
        top_b[i, :len(ranked)] = ranked
        top_s[i, :len(ranked)] = [tot[b] for b in ranked]
    return top_b, top_s, pop


def interest_clusters(x, k=3, iters=10):
    """이력 책 embedding(행 정규화, 마지막 행이 직전 책)의 k-means. 직전 책에서 시작해 가장 먼 점을 차례로 고르는 초기화이고
    군집 번호와 정규화한 중심을 낸다."""
    c = [x[-1]]
    for _ in range(k - 1):
        c.append(x[np.argmin(np.max(x @ np.stack(c).T, 1))])
    c = np.stack(c)
    for _ in range(iters):
        a = np.argmax(x @ c.T, 1)
        c = np.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        c /= np.linalg.norm(c, axis=1, keepdims=True)
    return np.argmax(x @ c.T, 1), c


DAY = 86400.0
GAP_QS = (0.5, 0.75, 0.9)
N_RECENT_GAPS = 5


def placeholder_date(ts):
    """날짜만 있는 기록 중 매월 1일(1월 1일 포함) 자리표시 날짜."""
    h = ts % DAY
    day = (ts - h).astype("datetime64[s]").astype("datetime64[D]")
    return date_only(ts) & (day == day.astype("datetime64[M]").astype("datetime64[D]"))


def gap_history(h, n_users, books, handle=True):
    """사용자 자기 간격 이력 feature.
    h는 실제 순서(reverse_tie_blocks)의 입력 이력이고 u 열이 0..n_users-1 사용자 번호다. handle이면 자리표시 날짜 기록을
    간격 계산에서 빼고 같은 시각 묶음을 한 번의 등록으로 센다. 간격 단위는 일이다."""
    u_all, ts_all = h.u.to_numpy(), h.ts.to_numpy()
    keep = np.ones(len(h), bool)
    if handle:
        keep &= ~placeholder_date(ts_all)
        keep &= np.r_[True, (u_all[1:] != u_all[:-1]) | (ts_all[1:] != ts_all[:-1])]
    u, ts = u_all[keep], ts_all[keep]
    same = np.r_[False, u[1:] == u[:-1]]
    g = pd.DataFrame({"u": u[same], "d": (ts[same] - np.r_[ts[:1], ts[:-1]][same]) / DAY})
    q = g.groupby("u").d.quantile(list(GAP_QS)).unstack()
    out = pd.DataFrame(index=range(n_users))
    for x in GAP_QS:
        out[f"ug_q{int(x * 100)}"] = q.get(x)
    gg = g.groupby("u").d
    out["ug_r30"] = gg.apply(lambda d: (d >= 30).mean())
    out["ug_r365"] = gg.apply(lambda d: (d >= 365).mean())
    out["ug_ret30"] = gg.apply(lambda d: (d >= 30).sum())
    rk = g.groupby("u").cumcount(ascending=False)
    for j in range(N_RECENT_GAPS):
        out[f"ug_g{j + 1}"] = g[rk.to_numpy() == j].set_index("u").d
    last = h.groupby("u").tail(1).set_index("u").reindex(range(n_users))
    lb, lts = last.book_id.to_numpy(), last.ts.to_numpy()
    ok = ~np.isnan(lb)
    lbi = np.where(ok, lb, 0).astype(np.int64)
    out["ug_lastph"] = np.where(ok, placeholder_date(np.where(ok, lts, 0).astype(np.int64)), np.nan)
    ps = [parse_series(t) for t in books.title]
    key = pd.Series([p[0] if p else None for p in ps])
    vol = np.array([p[1] if p else np.nan for p in ps])
    vmax = pd.Series(vol).groupby(key).transform("max").to_numpy()
    out["ug_ser_end"] = np.where(ok & key.notna().to_numpy()[lbi], (vol[lbi] >= vmax[lbi]).astype(float), np.nan)
    out["ug_since_pub"] = np.where(ok, (lts - books.pub_ts.to_numpy()[lbi]) / DAY, np.nan)
    return out.astype(np.float32)


def decayed_transitions(hist, tau, n_books, n_groups=1, top=50, max_d=3):
    """같은 사용자 안 거리 1..max_d 쌍(같은 시각 묶음은 뒤집은 순서)을 1/d x exp(-경과일 / tau)로 가중해 센 전이 이웃 표.
    경과일은 hist 마지막 시각 기준이고 tau가 inf면 감쇠가 없다. n_groups가 2 이상이면 사용자를 user_id % n_groups 무리로 나눠
    무리 g의 표에서 그 무리 사용자가 보탠 쌍을 뺀다. 반환은 (idx, val)이고 모양은 (n_groups, n_books, top)이다.
    idx는 이웃 book_id(없으면 -1), val은 log(1 + 가중 횟수)이며 이웃은 가중 횟수 순이다."""
    h = reverse_tie_blocks(hist)
    u, b, t = h["user_id"].to_numpy(), h["book_id"].to_numpy(), h["ts"].to_numpy().astype(np.float64)
    age = (t.max() - t) / 86400.0
    parts = []
    for d in range(1, max_d + 1):
        ok = u[d:] == u[:-d]
        w = (1.0 / d) * (np.exp(-age[d:][ok] / tau) if np.isfinite(tau) else np.ones(ok.sum()))
        parts.append(pd.DataFrame({"g": u[d:][ok] % n_groups, "a": b[:-d][ok], "b": b[d:][ok], "w": w}))
    p = pd.concat(parts, ignore_index=True)
    p = p[p.a != p.b]
    by_g = p.groupby(["g", "a", "b"], sort=False).w.sum()
    total = by_g.groupby(level=["a", "b"]).sum()
    idx = np.full((n_groups, n_books, top), -1, dtype=np.int64)
    val = np.zeros((n_groups, n_books, top), dtype=np.float32)
    gl = by_g.index.get_level_values("g")
    for g in range(n_groups):
        # 빼기 대신 다른 무리의 쌍만 더해 남는 값이 정확히 0인 쌍을 이웃에서 뺀다
        c = total if n_groups == 1 else by_g[gl != g].groupby(level=["a", "b"]).sum()
        c = c[c > 0].reset_index(name="c").sort_values(["a", "c"], ascending=[True, False])
        c = c.groupby("a", sort=False).head(top)
        pos = c.groupby("a", sort=False).cumcount().to_numpy()
        idx[g, c.a.to_numpy(), pos] = c.b.to_numpy()
        val[g, c.a.to_numpy(), pos] = np.log1p(c.c.to_numpy())
    return idx, val
