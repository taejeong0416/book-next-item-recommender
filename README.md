# 도서 Next-Item 추천 대회 3위 솔루션

사용자의 읽기 이력을 보고 다음에 읽을 책 20권을 순위대로 추천하는 모델이다. 부산대학교 Information Retrieval and Recommender Systems 수업(2026년 가을)의 개인전 대회에서 참가자 16명 중 3위를 했다.

| 모델 | Public NDCG@20 | Private NDCG@20 |
|---|:---:|:---:|
| MF (baseline) | 0.2158 | 0.2126 |
| SASRec (baseline) | 0.3271 | 0.3215 |
| **최종 모델** | **0.3678** | **0.3669** |

데이터는 사용자 46,272명이 책 46,629권을 읽은 기록 1,933,780건과 책 정보, 리뷰다.

## 모델

후보를 넓게 모은 뒤 순위를 다시 매기는 2단계 추천 모델이다.

![후보 생성, feature, reranker, ensemble로 이어지는 모델 구조](docs/images/architecture.png)

### 후보 생성

사용자마다 약 370권을 모은다. 정답의 약 72%가 이 안에 들어 있다.

- Transition: 최근 20권에서 이어 읽을 확률이 높은 책
- SASRec: 읽은 순서를 학습한 Transformer 모델
- EASE: 함께 읽힌 책을 학습한 선형 모델
- 규칙: 읽던 시리즈의 다음 권, 읽은 저자의 다른 책

### Feature

- 후보 생성 모델과 추가 모델(RP3beta, ItemKNN, GRU4Rec, 책 속성을 넣은 SASRec 등)의 점수와 순위
- 시리즈 진행도, 저자와 출판사 일치, 최근 읽던 시리즈를 계속 읽는 비율
- 사용자가 읽던 시점의 책 인기
- Qwen2.5-7B-Instruct로 책 설명에서 뽑은 시리즈, 장르, 분위기
- 책 텍스트(Qwen3-Embedding-0.6B)와 표지(SigLIP) embedding 유사도

### Reranker와 ensemble

- LightGBM: LambdaRank로 학습하고 seed 12개를 평균
- PLR 신경망: 수치 feature를 주기 함수 embedding으로 바꾼 MLP. 설정이 다른 3종을 평균
- 두 점수를 사용자별 z-score로 맞춘 뒤 0.4 대 0.6으로 합산

## 단계별 성능

| 구성 | Public NDCG@20 |
|---|:---:|
| Transition | 0.2971 |
| Transition + SASRec + EASE | 0.3273 |
| LightGBM reranker 추가 | 0.3541 |
| Feature 추가와 LightGBM 튜닝 | 0.3651 |
| PLR 신경망 ensemble | 0.3665 |
| 신경망 feature와 학습 데이터 확장 (최종) | 0.3678 |

모델과 feature는 사용자마다 마지막으로 읽은 책을 정답으로 둔 로컬 검증 점수로 골랐다.

## 폴더 구조

```
├── src/              데이터 로더, 평가 지표, SASRec, 공용 feature
├── experiments/      후보 생성, feature, reranker, 신경망
├── submissions/      최종 학습과 예측
├── config/           ensemble 구성
├── run_final.sh      전체 파이프라인
└── run_search.sh     하이퍼파라미터 탐색
```

## 실행 방법

Linux, 24GB GPU 2장, RAM 256GB, 디스크 250GB 이상이 필요하다. RTX A5000 2장으로 약 49시간 걸린다.

대회 데이터는 저장소에 없다. `data/`에 `interactions.csv`, `books.csv`, `reviews.csv`를, `docs/`에 `submission_sample.csv`를 둔 뒤 실행한다.

```bash
conda create -n recsys python=3.12 -y
conda activate recsys
pip install -r requirements.txt
GPU_A=0 GPU_B=1 bash run_final.sh
```

## 참고 자료

- SASRec (ICDM 2018): https://arxiv.org/abs/1808.09781
- EASE (WWW 2019): https://arxiv.org/abs/1905.03375
- PLR embedding (NeurIPS 2022): https://arxiv.org/abs/2203.05556
- ExtractGPT, 책 속성 추출 프롬프트 (2024): https://arxiv.org/abs/2310.12537
