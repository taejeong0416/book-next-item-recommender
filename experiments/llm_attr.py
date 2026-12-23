"""LLM 책 속성 추출과 그 속성으로 만든 feature 묶음의 측정.

책마다 title, publisher, description 앞부분을 pretrained LLM에 넣어 시리즈, 장르, 프랜차이즈 등 속성을 JSON으로 받는다.
프롬프트는 속성 이름 목록과 손으로 쓴 예시를 붙이는 ExtractGPT 설정이다(Brinkmann et al., arXiv 2310.12537). 손 라벨
experiments/llm_attr_labels.jsonl은 표본 200권(books.csv sample random_state 0)의 일부 속성이고 F1 비교에만 쓴다.
서버 GPU: CUDA_VISIBLE_DEVICES=N python -u -m experiments.llm_attr extract <shard> <shard 수>   (results/llm_attr/raw_<shard>.jsonl)
         python -u -m experiments.llm_attr merge     (raw를 합쳐 파싱하고 attrs.pkl, 실패 비율을 남긴다)
         python -u -m experiments.llm_attr score     (손 라벨 F1과 regex 파서 비교, f1.json)
         python -u -m experiments.llm_attr leak <이름> ...   (정답 인기 구간별 이득, report.json)
MODEL로 모델을, N으로 앞 N권만 돌리는 표본 실행을, BATCH로 batch 크기를, OUT으로 leak의 후보 표 폴더를 바꾼다.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_books, load_interactions
from src.features import norm, parse_series
from src.metrics import paired
from src.split import leave_last_out

R = Path("results/llm_attr")
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
LABELS = Path(__file__).with_name("llm_attr_labels.jsonl")
# description 중앙값이 429자라 절반 넘는 책은 통째로 들어간다
DESC_CHARS = 500
# 예시 출력이 130-200 token이고 CJK 제목 책은 256 token에서 잘렸다(표본 실행)
MAX_NEW = 384
GENRES = ["superhero", "manga_shonen", "manga_shojo", "manga_seinen", "manga_josei", "fantasy", "science_fiction",
          "horror", "mystery_crime", "romance", "comedy_humor", "slice_of_life", "action_adventure", "historical",
          "memoir_biography", "nonfiction", "kids", "literary_drama", "lgbtq", "sports", "war_military"]
# 첫 LLM 패스에서 전체 책에 30회 이상 나온 목록 밖 장르 중 목록 장르 하나와 뜻이 같은 것(손 라벨과 무관하게 정함)
GENRE_SYN = {"adventure": "action_adventure", "adventure_adventure": "action_adventure", "biography": "memoir_biography",
             "drama": "literary_drama", "manga_shoujo": "manga_shojo", "manga_shounen": "manga_shonen",
             "crime": "mystery_crime", "detective": "mystery_crime", "history": "historical", "military": "war_military",
             "sci-fi": "science_fiction", "children": "kids"}
# 스키마의 장르 상한
MAX_GENRES = 3
KINDS = ["volume", "issue", "omnibus", "none"]
FORMATS = ["collected", "issue", "omnibus", "graphic_novel", "comic_strip", "artbook", "other"]
AUDIENCES = ["kids", "teen", "adult"]

SYSTEM = ("You extract attributes of comic books, manga and graphic novels from their catalog entry. "
          "Answer with one JSON object and nothing else. Use null or [] when an attribute is unknown.")
SCHEMA = f"""Attributes:
series: series name without volume or issue numbers, keep a run year like "(2016-)"; null if the book is not part of a series
vol: first volume or issue number (number) or null
vol_end: last number when the book collects a range like "#1-3" or "Volumes 1-3", else null
kind: one of {KINDS} (volume = numbered collected volume, issue = single issue, omnibus = collects several volumes or issues)
side_story: true for side stories, decimal volumes like #0.5, one-shots outside the main numbering, art books
collects: {{"series": name, "from": number, "to": number}} when the description says which issues it collects, else null
franchise: the larger franchise or main character family (e.g. "Batman", "X-Men", "Star Wars"), null if none
characters: up to 3 main characters
event: crossover event name (e.g. "Civil War", "Secret Wars") or null
genre: up to 3 from {GENRES}
subgenre: up to 2 short free-text subgenres within the genre (e.g. "isekai", "team book", "villain-centered")
mood: up to 2 from ["dark", "light", "serious", "humorous", "romantic", "tense"]
themes: up to 3 short themes (e.g. "coming of age", "revenge", "family", "war", "identity")
work: work title without edition, format or translation words, in the original language if known
format: one of {FORMATS}
publisher: canonical publisher company name (e.g. "Marvel", "DC Comics", "Dark Horse")
audience: one of {AUDIENCES}
awards: true if the description mentions an award or bestseller list"""

# 손으로 쓴 예시 5권. 손 라벨 표본(llm_attr_labels.jsonl)과 겹치지 않는 책이다
DEMOS = [
    ({"title": "Saga, Volume 3 (Saga, #3)", "publisher": "Image Comics",
      "description": "From the Hugo Award-winning duo of Brian K. Vaughan and Fiona Staples, Saga is the sweeping tale of one young family fighting to find their place in the universe. Collects Saga #13-18."},
     {"series": "Saga", "vol": 3, "vol_end": None, "kind": "volume", "side_story": False,
      "collects": {"series": "Saga", "from": 13, "to": 18}, "franchise": None, "characters": ["Alana", "Marko", "Hazel"],
      "event": None, "genre": ["science_fiction", "fantasy", "romance"], "subgenre": ["space opera"],
      "mood": ["dark", "romantic"], "themes": ["family", "war"], "work": "Saga", "format": "collected",
      "publisher": "Image Comics", "audience": "adult", "awards": True}),
    ({"title": "Civil War: Amazing Spider-Man (Amazing Spider-Man (1999-2013) #532-538)", "publisher": "Marvel",
      "description": "Peter Parker unmasks before the world in support of the Superhuman Registration Act, and Spider-Man is caught between Iron Man and Captain America."},
     {"series": "Amazing Spider-Man (1999-2013)", "vol": 532, "vol_end": 538, "kind": "omnibus", "side_story": False,
      "collects": {"series": "Amazing Spider-Man", "from": 532, "to": 538}, "franchise": "Spider-Man",
      "characters": ["Spider-Man", "Iron Man", "Captain America"], "event": "Civil War", "genre": ["superhero"],
      "subgenre": ["event tie-in"], "mood": ["serious", "tense"], "themes": ["identity", "loyalty"],
      "work": "Civil War: Amazing Spider-Man", "format": "collected", "publisher": "Marvel", "audience": "teen",
      "awards": False}),
    ({"title": "鬼滅の刃 5 [Kimetsu no Yaiba 5] (Demon Slayer: Kimetsu no Yaiba, #5)", "publisher": "Shueisha",
      "description": ""},
     {"series": "Demon Slayer: Kimetsu no Yaiba", "vol": 5, "vol_end": None, "kind": "volume", "side_story": False,
      "collects": None, "franchise": "Demon Slayer", "characters": ["Tanjiro Kamado", "Nezuko Kamado"], "event": None,
      "genre": ["manga_shonen", "action_adventure", "fantasy"], "subgenre": ["dark fantasy"], "mood": ["dark", "tense"],
      "themes": ["family", "revenge"], "work": "鬼滅の刃", "format": "collected", "publisher": "Shueisha",
      "audience": "teen", "awards": False}),
    ({"title": "Batman (2016-) #12", "publisher": "DC Comics",
      "description": "\"I Am Suicide\" part four. Batman and his team break into Santa Prisca to free Psycho-Pirate from Bane."},
     {"series": "Batman (2016-)", "vol": 12, "vol_end": None, "kind": "issue", "side_story": False, "collects": None,
      "franchise": "Batman", "characters": ["Batman", "Bane", "Catwoman"], "event": None, "genre": ["superhero"],
      "subgenre": ["crime"], "mood": ["dark"], "themes": ["redemption"], "work": "Batman", "format": "issue",
      "publisher": "DC Comics", "audience": "teen", "awards": False}),
    ({"title": "Fun Home: A Family Tragicomic", "publisher": "Mariner Books",
      "description": "A memoir about growing up in a funeral home with a closeted father, by Alison Bechdel. A New York Times bestseller."},
     {"series": None, "vol": None, "vol_end": None, "kind": "none", "side_story": False, "collects": None,
      "franchise": None, "characters": ["Alison Bechdel", "Bruce Bechdel"], "event": None,
      "genre": ["memoir_biography", "lgbtq", "literary_drama"], "subgenre": ["family memoir"], "mood": ["serious"],
      "themes": ["family", "identity", "coming of age"], "work": "Fun Home", "format": "graphic_novel",
      "publisher": "Houghton Mifflin Harcourt", "audience": "adult", "awards": True}),
]


def entry(r):
    d = r["description"] if isinstance(r.get("description"), str) else ""
    p = r["publisher"] if isinstance(r.get("publisher"), str) else ""
    return f"title: {r['title']}\npublisher: {p}\ndescription: {d[:DESC_CHARS]}"


def prompt(r):
    msgs = [{"role": "system", "content": SYSTEM + "\n\n" + SCHEMA}]
    for x, y in DEMOS:
        msgs += [{"role": "user", "content": entry(x)}, {"role": "assistant", "content": json.dumps(y, ensure_ascii=False)}]
    return msgs + [{"role": "user", "content": entry(r)}]


def books():
    bk = load_books().sort_values("book_id").reset_index(drop=True)
    assert (bk.book_id.to_numpy() == np.arange(len(bk))).all()
    return bk


def extract(shard, nshard):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    R.mkdir(parents=True, exist_ok=True)
    bk = books()
    if n := os.environ.get("N"):
        bk = bk.head(int(n))
    bk = bk.iloc[shard::nshard]
    out = R / f"raw_{shard}.jsonl"
    done = {json.loads(line)["book_id"] for line in open(out, encoding="utf-8")} if out.exists() else set()
    todo = bk[~bk.book_id.isin(done)]
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    # 서버 환경에 accelerate가 없어 device_map 대신 모델을 직접 옮긴다
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16 if gpu else torch.float32)
    model.to("cuda" if gpu else "cpu").eval()
    bs = int(os.environ.get("BATCH", "16"))
    import time
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), bs):
            part = todo.iloc[i:i + bs]
            texts = [tok.apply_chat_template(prompt(r), tokenize=False, add_generation_prompt=True) for _, r in part.iterrows()]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            raw = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for b, s in zip(part.book_id, raw):
                f.write(json.dumps({"book_id": int(b), "raw": s}, ensure_ascii=False) + "\n")
            f.flush()
            if i == 0 or (i // bs) % 50 == 0:
                rate = (i + len(part)) / (time.time() - t0)
                print(f"shard {shard}: {i + len(part):,}/{len(todo):,}권, 초당 {rate:.2f}권, 남은 시간 약 {(len(todo) - i - len(part)) / rate / 60:.0f}분", flush=True)


def parse(s):
    m = re.search(r"\{.*\}", s or "", re.S)
    if not m:
        return None
    # 0으로 시작하는 숫자("vol": 08)는 JSON이 아니라 앞자리 0을 뗀다
    txt = re.sub(r"(:\s*)0+(\d)", r"\1\2", m.group(0))
    try:
        d = json.loads(txt)
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def genre_list(gs):
    """동의어를 목록 장르로 바꾸고 목록 밖 장르를 버린 뒤 앞에서 MAX_GENRES개까지 둔다"""
    out = []
    for x in gs if isinstance(gs, list) else []:
        x = GENRE_SYN.get(x, x) if isinstance(x, str) else None
        if x in GENRES and x not in out:
            out.append(x)
    return out[:MAX_GENRES]


def merge():
    rows = [json.loads(line) for f in sorted(R.glob("raw_*.jsonl")) for line in open(f, encoding="utf-8")]
    df = pd.DataFrame(rows).drop_duplicates("book_id").set_index("book_id").sort_index()
    df["attr"] = df.raw.map(parse)
    # 채점과 reranker 묶음이 같은 장르를 보게 여기서 한 번 정규화한다
    for a in df.attr:
        if a is not None:
            a["genre"] = genre_list(a.get("genre"))
    fail = float(df.attr.isna().mean())
    df[["attr"]].to_pickle(R / "attrs.pkl")
    json.dump({"books": len(df), "parse_fail": fail}, open(R / "merge.json", "w"))
    print(f"책 {len(df):,}권, JSON 파싱 실패 {fail:.4f}", flush=True)


def series_keys(at, bk, merge_keys=True, nan_bug=False):
    """책별 시리즈 키와 권 번호(시작, 끝). regex 키가 빈 책은 LLM 키를 쓰고, merge_keys면 LLM 시리즈명이 있는 책은
    regex 키 대신 LLM 키로 둬 표기 차이 키를 합친다(손 라벨 F1이 regex보다 낮으면 merge_keys를 끈다).
    nan_bug면 대회 중 판의 결함(regex 키 결측이 NaN이라 빈 키를 채우지 못함)을 그대로 재현한다. 제출 모델의 lser가 이 판이다"""
    ps = [parse_series(t) for t in bk.title]
    key = np.array([x[0] if x else (np.nan if nan_bug else None) for x in ps], dtype=object)
    vol = np.array([x[1] if x else np.nan for x in ps], dtype=float)
    end = np.full(len(bk), np.nan)
    for b, a in at.items():
        if not a or not a.get("series"):
            continue
        if key[b] is not None and not merge_keys:
            continue
        key[b] = _key(a["series"]) + ("|i" if a.get("kind") == "issue" else "|v")
        vol[b] = _num(a.get("vol"))
        end[b] = _num(a.get("vol_end"))
    return key, vol, np.where(np.isnan(end), vol, end)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def labels():
    return [json.loads(line) for line in open(LABELS, encoding="utf-8-sig")]


def _key(s):
    return norm(str(s)) if s else ""


def _f1(pred, gold):
    """집합 F1. 둘 다 비면 1"""
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    tp = len(p & g)
    return 0.0 if tp == 0 else 2 * tp / (len(p) + len(g))


def score():
    """손 라벨 속성별 정확도. 시리즈명과 권 번호는 regex 파서와 같은 기준으로 비교한다"""
    at = pd.read_pickle(R / "attrs.pkl").attr
    bk = books()
    res = {k: [] for k in ("series", "series_regex", "series_fill", "vol", "vol_regex", "kind", "franchise", "genre", "audience", "format")}
    for g in labels():
        a = at.get(g["book_id"]) or {}
        ps = parse_series(bk.title[g["book_id"]])
        res["series"].append(_key(a.get("series")) == _key(g["series"]))
        res["series_regex"].append((ps[0].split("|")[0] if ps else "") == _key(g["series"]))
        # regex 키가 빈 책에서 LLM 시리즈명이 맞는지(이 책들만 LLM 키로 채운다)
        if not ps:
            res["series_fill"].append(_key(a.get("series")) == _key(g["series"]))
        res["vol"].append(a.get("vol") == g["vol"] or (a.get("vol") is not None and g["vol"] is not None and float(a["vol"]) == float(g["vol"])))
        res["vol_regex"].append((ps[1] if ps else None) == (float(g["vol"]) if g["vol"] is not None else None))
        res["kind"].append(a.get("kind") == g["kind"])
        res["franchise"].append(_f1([_key(a.get("franchise"))] if a.get("franchise") else [], [_key(g["franchise"])] if g["franchise"] else []))
        res["genre"].append(_f1(a.get("genre") or [], g["genre"]))
        if g["audience"]:
            res["audience"].append(a.get("audience") == g["audience"])
        res["format"].append(a.get("format") == g["format"])
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["n_fill"] = len(res["series_fill"])
    json.dump(out, open(R / "f1.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def leak_check(names, out=Path(os.environ.get("OUT", "results/rerank3"))):
    """정답 인기 구간(상위 1,000위, 1,001-5,000위, 5,001위 밖)별 기준(REF, 기본 bpabc) 대비 이득과, 상위 구간의 이득 비중 /
    사용자 비중(Zhang et al., arXiv 2602.13626)"""
    ref = os.environ.get("REF", "bpabc")
    df = load_interactions()
    hist, target = leave_last_out(df, 1)
    users = np.load(out / "y1.npz")["users"]
    rank = hist.book_id.value_counts().rank(ascending=False, method="first")
    r = rank.reindex(target.reindex(users).to_numpy()).fillna(np.inf).to_numpy()
    bins = np.digitize(r, [1000.5, 5000.5])
    rep = {}
    for n in names:
        d = [np.load(out / f"fold1_{n}{s}.npy") - np.load(out / f"fold1_{ref}{s}.npy") for s in ("", "_s1", "_s2")]
        d = np.mean(d, axis=0)
        tot = d.sum()
        share = [float(d[bins == j].sum() / tot) if tot else float("nan") for j in range(3)]
        rep[n] = {"gain": float(d.mean()), "gain_share": share, "user_share": [float((bins == j).mean()) for j in range(3)],
                  "top_ratio": share[0] / max(float((bins == 0).mean()), 1e-12),
                  "by_bin": [float(d[bins == j].mean()) for j in range(3)],
                  "se": float(paired([d], [np.zeros_like(d)])["se"])}
        print(n, json.dumps(rep[n]), flush=True)
    json.dump(rep, open(R / ("report.json" if ref == "bpabc" else f"report_{ref}.json"), "w"), indent=1)


def seg_check(names, out=Path(os.environ.get("OUT", "results/rerank3"))):
    """fold1 사용자 구간별 기준(REF) 대비 이득(seed 0-2 평균): 이력 속 regex 키 없는 책 비율,
    독자 계열 u_group, 정답 간격 구간, 이력 길이 구간"""
    from experiments.rerank import UGROUPS
    from src.segments import answer_ts
    ref = os.environ.get("REF", "bpabc")
    df = load_interactions()
    hist, target = leave_last_out(df, 1)
    users = np.load(out / "y1.npz")["users"]
    bk = books()
    nokey = np.array([parse_series(t) is None for t in bk.title])
    h = hist.assign(nk=nokey[hist.book_id.to_numpy()])
    g = h.groupby("user_id")
    last = g.ts.max().reindex(users).to_numpy()
    gap = answer_ts(df, 1).reindex(users).to_numpy() - last
    ug = pd.read_pickle(out / "cand1.pkl").groupby("u").u_group.first().reindex(range(len(users))).to_numpy()
    seg = {"키 없는 책 비율": pd.cut(g.nk.mean().reindex(users).to_numpy(), [-0.01, 0.25, 0.5, 0.75, 1.0],
                                    labels=["0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1"]),
           "독자 계열": pd.Series(ug).map(lambda x: dict(enumerate(UGROUPS)).get(x, str(x))),
           "정답 간격": pd.cut(gap, [-np.inf, 0, 86400, 30 * 86400, 365 * 86400, np.inf],
                             labels=["같은 시각", "1일 미만", "1-30일", "30일-1년", "1년 이상"]),
           "이력 길이": pd.cut(g.size().reindex(users).to_numpy(), [0, 8, 16, 38, np.inf], labels=["5-8", "9-16", "17-38", "39 이상"])}
    rep = {}
    for n in names:
        d = np.mean([np.load(out / f"fold1_{n}{s}.npy") - np.load(out / f"fold1_{ref}{s}.npy") for s in ("", "_s1", "_s2")], axis=0)
        rep[n] = {}
        for name, s in seg.items():
            tab = pd.DataFrame({"s": np.asarray(s), "d": d}).groupby("s", observed=True).d.agg(["size", "mean"])
            rep[n][name] = {str(i): [int(r["size"]), float(r["mean"])] for i, r in tab.iterrows()}
            print(n, name, " ".join(f"{i} {int(r['size'])}명 {r['mean']:+.4f}" for i, r in tab.iterrows()), flush=True)
    json.dump(rep, open(R / f"seg_{ref}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    R.mkdir(parents=True, exist_ok=True)
    if cmd == "extract":
        extract(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "merge":
        merge()
    elif cmd == "score":
        score()
    elif cmd == "leak":
        leak_check(sys.argv[2:])
    elif cmd == "seg":
        seg_check(sys.argv[2:])
