"""fold0(train 전체 입력, test 사용자) base 모델 상위 100권을 캐시 없이 만든다.

fold 1-4 출력과 같은 파일 이름과 형식으로 results/ 아래에 쓴다. SASRec의 fold0 출력은 experiments.sasrec_tune이 만든다.

서버 CPU: python -u -m submissions.fold0_base
"""
import numpy as np
import scipy.sparse as sp

from experiments.rerank import R
from experiments.text_emb import last_top
from src.cf import ease, itemknn, rp3beta, user_top
from src.data import load_interactions, load_user_ids
from src.features import two_hop_transition

EASE_LAMBDA = 100  # fold 1-3 평균으로 고른 값


def save(path, users, make):
    if path.exists():
        return
    b, s = make()
    np.savez_compressed(path, users=users, books=b, scores=s, y=np.full(len(users), -1))
    print(f"{path} 저장", flush=True)


def main():
    df, users = load_interactions(), load_user_ids()
    for d in ("blend", "ease", "cf_blend"):
        (R / d).mkdir(parents=True, exist_ok=True)
    # 2-hop transition
    save(R / "blend/e036_top0.npz", users, lambda: two_hop_transition(df, users)[:2])
    # 끝 20권 1/j 사용자 벡터의 EASE, RP3beta, ItemKNN
    save(R / f"ease/ease{EASE_LAMBDA}_top0.npz", users, lambda: user_top(df, users, ease(df, EASE_LAMBDA)))
    save(R / "cf_blend/rp3_top0.npz", users, lambda: user_top(df, users, rp3beta(df)))
    save(R / "cf_blend/knn_top0.npz", users, lambda: user_top(df, users, itemknn(df)))
    # 텍스트 embedding 이웃(마지막 책 기준, 끝 20권 기준)
    W = sp.load_npz(R / "text_emb/nbr100.npz")
    save(R / "text_emb/last_top0.npz", users, lambda: last_top(df, users, W))
    save(R / "text_emb/u20_top0.npz", users, lambda: user_top(df, users, W))


if __name__ == "__main__":
    main()
