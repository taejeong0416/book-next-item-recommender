#!/usr/bin/env bash
# 하이퍼파라미터 탐색 명령. 최종 예측(run_final.sh)에 쓴 값을 고른 실험을 다시 돌린다.
#
# 사용: GPU_A=0 GPU_B=1 bash run_search.sh <절 번호>...     (예: bash run_search.sh 2 6)
# run_final.sh 1-6단계가 끝난 폴더에서 실행한다. 0절(fold 6 보충)은 7-13절보다 먼저 한 번 돌린다.
#
# 고른 값은 코드에 상수로 들어 있어 이 스크립트를 돌려도 최종 예측은 바뀌지 않는다.
# 절마다 결과가 남는 곳과 고른 기준을 주석에 적었다. fold1이 0.0005 이상 오르고 fold2 B도 오르면 채택한다.
# 개발 때는 같은 명령을 여러 사슬 스크립트로 나눠, 서버 메모리와 GPU가 빌 때마다 띄웠다.
set -euo pipefail
cd "$(dirname "$0")"

GPU_A=${GPU_A:-0}
GPU_B=${GPU_B:-1}
X="python -u -W ignore -m"
R="$X experiments.rerank"
RR=results/rerank3
P2="$X experiments.gap_prior2 $RR"
# GBDT reranker가 쓰는 feature 묶음(로컬 판정용 alp14 계열)
G="model item user pair prev trans cmp eall bpa bpb bpc lser sas14 efull cfull lead ptail anext"
export OMP_NUM_THREADS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8
sfx() { [ "$1" = 0 ] || echo "_s$1"; }   # seed 0은 접미사 없음, seed s는 _s<s>

# 0. 로컬 reranker 학습 fold 6의 묶음과 fold2 A/B 판정용 사용자 행 파일
#    run_final.sh는 fold 6을 참조 열까지만 만든다. 로컬 학습은 fold 3, 4, 6을 쓴다
s0() {
  for s in 0 1 2; do
    SPLIT=1 FOLDS=6 SEED=$s CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.sasrec_tune train results/sasrec_tune p17_a2s
    TG_MODE=g4 FOLDS=6 SEED=$s CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.sasrec_tune train results/sasrec_tune p101_tg
    SEED=$s CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.nest_model train results/nest 6 1
    SEED=$s NOPOP=1 $X experiments.nest_model books results/nest 6
  done
  FOLDS=6 CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.gru4rec out results/gru4rec g512_d5
  # run_final.sh 5단계 둘째 반복을 fold 6으로
  local k=6
  FOLDS=$k $X experiments.bpers feat $RR
  FOLDS=$k LLM_MERGE=0 $R llm $RR
  FOLDS=$k $R llm_rule $RR
  FOLDS=$k KEY=llm $R llm2 $RR
  FOLDS=$k KEY=stem $R llm2 $RR
  FOLDS=$k $R ugap $RR
  FOLDS=$k FEAT=sas17,sas17a SAS17=p17_a2s $R feat $RR
  FOLDS=$k $R img $RR
  FOLDS=$k FEAT=nest NEST=a1_r1 $R feat $RR
  FOLDS=$k $R cfull $RR
  FOLDS=$k CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.cease full results/cease
  FOLDS=$k $R cefull $RR
  for c in anext lead ptail mhit serpath; do FOLDS=$k $R $c $RR; done
  FOLDS=$k FEAT=tg TG=p101_tg $R feat $RR
  # run_final.sh 6단계를 fold 6으로
  for c in upop csls ctail ical; do FOLDS=6 $R $c $RR; done
  FOLDS=6 FEAT=gru GRU=g512_d5 $R feat $RR
  for s in 0 1 2; do FOLDS=6 SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_tune full results/sasrec_tune $RR; done
  FOLDS=6 $R a2full $RR
  # fold 1, 2 사용자 feature 행(fold2 A/B 나눔과 판정이 읽는다)
  mkdir -p results/gap_prior
  python -c "from pathlib import Path; from experiments.gap_prior import ufeat; [ufeat(Path('results/rerank3'), k) for k in (1, 2)]"
}

# 1. 2-hop transition γ (0.1, 0.3, 1.0). fold 1-3
#    결과: 로그의 "짝지은 차이(변형 - transition)". 세 fold 합이 가장 높고 세 fold 모두 오른 0.3을 골랐다(src/features.py 기본값)
s1() {
  $X experiments.graph_cf results/graph
}

# 2. EASE λ (10, 30, 100, 500, 2000). fold 1-3
#    결과: 로그의 "fold<k> λ ... ndcg20". 세 fold 평균이 가장 높은 100을 골랐다(run_final.sh 2단계 인자)
s2() {
  FOLDS=123 $X experiments.ease train results/ease_search 10 30 100 500 2000
}

# 3. 후보 blend 가중. (a) 모델별 가중 조합 9개, fold 1-3 (b) 0.1 간격 격자 36개, fold 3, 4
#    (a) 합산이 비슷하면 모델이 적은 transition 0.25, EASE 0.25, SASRec 0.5를 골랐다
#    (b) 최고 격자도 지금 가중보다 +0.0005 이하라 지금 가중을 두었다(experiments/rerank.py BLEND)
s3() {
  FOLDS=123 CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_tune train results/sasrec_tune len200_drop02
  $X experiments.ease eval results/ease 100 results/blend results/sasrec_tune results/cf_blend
  FOLDS=1234 $R wgrid $RR
}

# 4. SASRec 구조와 학습 설정. fold 5에서 단계마다 차이 0.003을 넘을 때만 바꾼다
#    결과: results/sasrec_fold5/trials.jsonl, best.json. 고른 값은 experiments/sasrec_tune.py fold5_best
#    label smoothing 0.1은 두 seed 평균이 문턱을 넘을 때만 넣기로 했고 +0.0017이라 넣지 않았다
s4() {
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_fold5 results/sasrec_fold5
  SEED=1 CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_fold5 results/sasrec_fold5 '{"ls": 0.1}'
}

# 5. SASRec 책 속성 입력 방식(A1 dif, A2 inout, A3 in, 간격 G1). fold 5 seed 0, 문턱 근처는 seed 1을 더 잰다
#    정한 순서에서 처음 통과한 변형을 고르고(A2 = p14_a2), fold 7 seed 0-2 평균이 fold5_best보다 높은지 확인한다
s5() {
  local C=('{"attr": "dif"}' '{"attr": "inout"}' '{"attr": "in"}' '{"hist_gap": true}')
  for c in "${C[@]}"; do SEED=0 CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_fold5 results/sasrec_fold5 "$c"; done
  python -m experiments.sasrec_fold5 near results/sasrec_fold5 "${C[@]}" | while read -r c; do
    SEED=1 CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_fold5 results/sasrec_fold5 "$c"
  done
  python -m experiments.sasrec_fold5 pick results/sasrec_fold5 "${C[@]}"
  for n in p14_a2 fold5_best; do for s in 0 1 2; do
    FOLDS=7 SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_tune train results/sasrec_tune $n
  done; done
  python -m experiments.sasrec_tune cmp results/sasrec_tune 7 p14_a2 fold5_best   # 종료 코드 0이면 통과
}

# 6. 둥지 SASRec 판(a0, a1). fold 5 seed 0-2 평균으로 고르고 fold 7 순위는 기록만 한다
#    결과: results/nest/pick.json. a1을 골랐다(run_final.sh 3단계 train 인자 1, 5단계 NEST=a1_r1)
s6() {
  for k in 5 7; do for s in 0 1 2; do for a in 0 1; do
    SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.nest_model train results/nest $k $a
  done; done; done
  for k in 5 7; do for s in 0 1 2; do SEED=$s NOPOP=1 $X experiments.nest_model books results/nest $k; done; done
  $X experiments.nest_model pick results/nest
}

# 7. GBDT 학습 설정(slow, base, binary). fold 3으로 학습, fold 1 판정
#    base는 83회에서 멈춰 학습률을 낮춘 slow를 골랐다. 당시 기본값(NEG 0.2, ESR 100)을 직접 준다
s7() {
  for s in 0 1 2; do
    FOLDS=123 SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_tune train results/sasrec_tune len200_drop02_window
  done
  FOLDS=123 $R build results/rerank
  FOLDS=123 $R ctx results/rerank
  for p in slow base binary; do TRAIN=3 NEG=0.2 ESR=100 SEED=0 $R fit results/rerank e056_$p $p model; done
}

# 8. GBDT reg_lambda (1, 10, 30, 100, 300). seed 0-2, fold 3, 4, 6으로 학습
#    결과: results/gap_prior2/reval_*.json, seedn_*.json. fold1 seed 평균 +0.0005 이상이고 fold2 B 평균이 양수면 통과.
#    100이 통과했고 300은 기각했다(experiments/rerank.py 설정 s_l100)
s8() {
  export OMP_NUM_THREADS=24
  for s in 0 1 2; do local x; x=$(sfx $s)
    SAVE2=1 SEED=$s $R fit $RR alp14$x slow $G
    SAVE2=1 SEED=$s REF=alp14$x $R fit $RR alp14l100$x s_l100 $G
    SAVE2=1 SEED=$s REF=alp14$x $R fit $RR alp14l30$x s_l30 $G
    SAVE2=1 SEED=$s REF=alp14l100$x $R fit $RR alp14l300$x s_l300 $G
  done
  SAVE2=1 SEED=0 REF=alp14 $R fit $RR alp14l1 s_l1 $G
  export GAPF=alp14l100   # fold2 early stopping 사용자(나머지를 A와 B로 나눈다)
  for N in l30 l100; do
    REF1=alp14 REF2=alp14 $P2 reval alp14$N
    $P2 seedn p89_$N alp14$N,alp14${N}_s1,alp14${N}_s2 alp14,alp14_s1,alp14_s2
  done
  REF1=alp14l100 REF2=alp14l100 $P2 reval alp14l300
  $P2 seedn p90_l300 alp14l300,alp14l300_s1,alp14l300_s2 alp14l100,alp14l100_s1,alp14l100_s2
  $P2 seedn p79_l1 alp14l1 alp14
  export OMP_NUM_THREADS=8
  unset GAPF
}

# 9. GBDT 그 밖의 축(bagging, min_child, feature_fraction, 정규화, 학습 행 수). seed 0
#    seed 0 fold1 +0.0003 이상이고 fold2 B 0 이상인 축이 없어 바꾸지 않았다. 8절의 alp14 결과가 필요하다
s9() {
  for a in bq mc2k mc8k ffn5 nonorm tr100 tr370; do
    SAVE2=1 SEED=0 REF=alp14 OMP_NUM_THREADS=24 $R fit $RR alp14$a s_$a $G
    GAPF=alp14l100 $P2 seedn p79_$a alp14$a alp14
  done
}

# 10. GBDT early stopping 인내(100, 500, 1000). 같은 seed끼리 fold1 짝지은 차이
#     500은 채택하고 1000은 seed 하나만 달라 기각했다
s10() {
  local G83="model item user pair prev trans cmp eall"
  for s in 0 1 2; do local x; x=$(sfx $s)
    ESR=100  TRAIN=34  SEED=$s $R fit $RR pa100$x slow $G83
    ESR=500  TRAIN=34  SEED=$s REF=pa100$x $R fit $RR pa500t34$x slow $G83
    ESR=500  TRAIN=346 SEED=$s $R fit $RR pa500$x slow $G83
    ESR=1000 TRAIN=346 SEED=$s REF=pa500$x $R fit $RR pa1000$x slow $G83
  done
}

# 11. GBDT 반복 수(제출 학습용 early stopping). 최종 GBDT 설정 alp14l100sp를 로컬 학습해 best iteration을 얻는다
#     seed 0-2가 3368, 2815, 3512였고 submissions/member_rerank.py MEMBERS["nestl100sp"]에 넣었다(seed 3-11은 평균 3232)
s11() {
  for s in 0 1 2; do local x; x=$(sfx $s)
    SAVE2=1 SEED=$s REF=alp14l100$x OMP_NUM_THREADS=24 $R fit $RR alp14l100sp$x s_l100 $G serpath 2>&1 | tee results/rerank3_alp14l100sp_s$s.log
  done
  grep -h "best iteration" results/rerank3_alp14l100sp_s*.log
  GAPF=alp14l100 REF1=alp14l100 REF2=alp14l100 $P2 reval alp14l100sp
  GAPF=alp14l100 $P2 seedn p96_sp alp14l100sp,alp14l100sp_s1,alp14l100sp_s2 alp14l100,alp14l100_s1,alp14l100_s2
}

# 12. PLR 신경망 σ, 입력 열 판(250열, 397열 wide, 결측 표시 열), 신경망 epoch
#     σ: seed 0의 fold2 early stopping NDCG가 가장 높은 값. 끝값이면 3배씩 넓혀 다시 잰다(results/plrnn/fit.log "고른 σ")
#     epoch: 로컬 학습에서 fold2 사용자로 잰 best epoch의 seed 가운데 값(plr 6, plrrestwide 5)을 run_final.sh 9단계에 넣었다
s12() {
  mkdir -p results/plrnn
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.plrnn fit $RR 2>&1 | tee results/plrnn/fit.log
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.plrnn fitmore $RR 2>&1 | tee results/plrnn/fitmore.log
  CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.plrnn fitwide $RR 2>&1 | tee results/plrnn/fitwide.log
  GAPF=alp14l100 $X experiments.plrnn judge2 $RR plrwide judge_wide | tee results/plrnn/judge_wide.log
  # 결측 표시 열: 통과하지 못해 넣지 않았다(results/plrnn/judge_misspair.json)
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.plrmiss fit $RR
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.plrmiss fit $RR wide
  GAPF=alp14l100 $X experiments.plrmiss judge $RR results/plrnn/judge_misspair.json
  # REST 묶음까지 든 판(plrrestwide)
  CUDA_VISIBLE_DEVICES=$GPU_A python -u -W ignore -c "
from pathlib import Path
from experiments import plrnn as P
P.fit(Path('results/rerank3'), arch='rest', wide=True)" 2>&1 | tee results/plrnn/fitrest.log
  GAPF=alp14l100 python -u -W ignore -c "
from pathlib import Path
from experiments import plrmiss as M
M.PAIRS = (('plrrestwide', 'plrwide'),)
M.judge(Path('results/rerank3'))" judge results/rerank3 results/plrnn/judge_rest.json | tee results/plrnn/judge_rest.log
  grep -E "^seed [012] σ 0.03: best epoch" results/plrnn/fit.log
  grep -ohE "best epoch [0-9]+" results/plrnn/fitrest.log
}

# 13. 신경망 학습 설정(c1 epoch 5, c2 dropout 0.4, c3 둘 다, c4 weight decay 0.1)과 블렌드 구성, 가중
#     여덟 구성과 신경망 가중 0-1(0.1 간격)을 fold2 A에서 골라 plr + plrrestwide + c4, 0.6이 나왔다(config/judge_set.json)
#     c4(plrrestwd)의 epoch 6은 fitset_3.log "설정 4"의 best epoch seed 가운데 값이다
s13() {
  export SRC=$RR OUT=results/plrnn
  local FIT='
import os
from pathlib import Path
import experiments.plrnn as P
BASE = dict(EPOCHS=8, DROP=0.2, WD=1e-4)
SETTINGS = {1: dict(EPOCHS=5), 2: dict(DROP=0.4), 3: dict(EPOCHS=5, DROP=0.4), 4: dict(WD=0.1)}
def seeds():
    for c in map(int, os.environ["SETS"].split(",")):
        for a, v in {**BASE, **SETTINGS[c]}.items():
            setattr(P, a, v)
        print(f"설정 {c}: {SETTINGS[c]}", flush=True)
        yield from (30 * c + s for s in range(3))
P.fit(Path(os.environ["SRC"]), arch="rest", wide=True, seeds=seeds())
'
  SETS=1,2 CUDA_VISIBLE_DEVICES=$GPU_A python -u -W ignore -c "$FIT" > $OUT/fitset_1.log 2>&1 & local a=$!
  SETS=3,4 CUDA_VISIBLE_DEVICES=$GPU_B python -u -W ignore -c "$FIT" > $OUT/fitset_3.log 2>&1 & local b=$!
  wait $a; wait $b
  GAPF=alp14l100 python -u -W ignore - <<'PY' | tee $OUT/judge_set.log
import json
import os
from pathlib import Path

import numpy as np

import experiments.restsub as R

P, S = R.P, R.S
src = Path("results/rerank3")
REF = ("plr", "plrrestwide")
files = {"plr": ["plr", *(f"plr_s{i}" for i in range(1, 6))], "plrrestwide": [f"plrrestwide{s}" for s in P.SEEDS], P.BASE: [P.BASE + s for s in P.SEEDS],
         **{f"c{c}": [f"plrrestwide_s{30 * c + s}" for s in range(3)] for c in (1, 2, 3, 4)}}
n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
# fold2에서 early stopping에 쓴 사용자를 빼고 A(구성 선택)와 B(판정)로 나눈다
es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
a_users, b_users = (q[~np.isin(q, es)] for q in S.split2(src, n[2]))
u, l, z = {}, {}, {}
for k in (1, 2):
    u[k], l[k] = S.rows(k)
    for m, fs in files.items():
        z[k, m] = sum(S.user_z(u[k], np.load(src / f"fold{k}_{f}_pred.npy"), n[k]) for f in fs) / len(fs)


def ev(k, c, w):
    # 신경망 판 평균과 GBDT를 사용자 안 z-score로 가중 평균한 순위의 지표
    return S.metrics(S.pos_rank(u[k], l[k], w * sum(z[k, m] for m in c) / len(c) + (1 - w) * z[k, P.BASE], n[k]))


nets = [x for c in (1, 2, 3, 4) for x in (("plr", f"c{c}"), (*REF, f"c{c}"))]
a = {(c, i): ev(2, c, i / 10)["ndcg"][a_users].mean() for c in nets for i in range(10 + 1)}
for c in nets:
    print(f"{'+'.join(c)} fold2 A: " + ", ".join(f"{i / 10:.1f} {a[c, i]:.5f}" for i in range(10 + 1)), flush=True)
c, i = max(a, key=a.get)
ref = {k: ev(k, REF, 0.6) for k in (1, 2)}
rep = {"net": c, "w": i / 10}
for key, q, w in (("판정", c, i / 10), *(("참고 " + "+".join(x), x, 0.6) for x in nets)):
    f1, f2 = S.cmp([ev(1, q, w)], [ref[1]]), S.cmp([ev(2, q, w)], [ref[2]], b_users)
    rep[key] = {"fold1": f1, "fold2_b": f2}
    print(f"JS {key} {'+'.join(q)} 가중 {w:.1f}, plr+plrrestwide 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
          f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}, fold1 recall@20 {f1['recall']['mean']:+.5f}", flush=True)
json.dump(rep, open(os.environ["OUT"] + "/judge_set.json", "w"), ensure_ascii=False, indent=1)
PY
  sed -n '/설정 4/,$p' $OUT/fitset_3.log | grep -ohE "best epoch [0-9]+"
}

[ $# -gt 0 ] || { echo "절 번호를 준다. 예: bash run_search.sh 0 8 11"; exit 1; }
for n in "$@"; do
  echo "== 탐색 $n 시작 $(date '+%F %T')"
  "s$n"
  echo "== 탐색 $n 끝 $(date '+%F %T')"
done
