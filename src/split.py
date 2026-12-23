"""leave-last-out 분할. 정답은 파일 순서 기준으로 뗀다."""
import pandas as pd


def leave_last_out(df: pd.DataFrame, k: int = 1):
    """사용자별 끝에서 k번째 행을 정답으로, 그 앞 행들을 입력으로 나눈다.

    k=3은 base 모델 반복 튜닝, k=2는 reranker 학습 시점이고, 이산 결정은 k=1-3 세 시점으로 판단한다.
    입력이 빈 사용자(기록이 k건뿐)는 정답에서 뺀다. 5-core라 k 4 이하에서는 빠지는 사용자가 없다.
    반환: (hist, target). target은 user_id 인덱스의 book_id Series.
    """
    pos_from_end = df.groupby("user_id").cumcount(ascending=False)  # 마지막 행이 0
    target = df.loc[pos_from_end == k - 1].set_index("user_id")["book_id"]
    hist = df.loc[pos_from_end >= k]
    target = target[target.index.isin(hist.user_id.unique())]
    return hist, target
