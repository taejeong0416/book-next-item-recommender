#!/usr/bin/env bash
# 제공 데이터(data/interactions.csv, books.csv, reviews.csv, docs/submission_sample.csv)만으로
# 최종 제출 submissions/pending/nnmix4t1234_avg.csv를 처음부터 만든다.
#
# 사용: GPU_A=0 GPU_B=1 bash run_final.sh            (처음부터)
#       GPU_A=0 GPU_B=1 FROM=5 bash run_final.sh     (5단계부터 다시)
#       GPU_A=0 GPU_B=1 UNTIL=4 bash run_final.sh    (4단계까지만)
# 저장소 루트(src/, experiments/, submissions/가 있는 곳)에서 실행한다.
# 단계마다 끝나면 results/final_stage<N>.done을 남긴다. 단계별 내용은 아래 s1-s9 주석에 있다.
set -euo pipefail
cd "$(dirname "$0")"

GPU_A=${GPU_A:-0}
GPU_B=${GPU_B:-1}
FROM=${FROM:-1}
UNTIL=${UNTIL:-9}
X="python -u -W ignore -m"
R="$X experiments.rerank"
RR=results/rerank3

# 결과에 영향을 주는 환경 변수를 비운다(각 명령에 필요한 값은 그 명령 앞에 직접 준다)
unset TRAIN CACHE CAND NITER OUT FOLD FOLDS FEAT SAS SAS14 SAS17 NEST TG GRU KEY EPOCHS LISTS NEWROWS \
      LLM_MERGE A2FULL_DIR TTA SPLIT SEED NAMES CH GAPF 2>/dev/null || true
export OMP_NUM_THREADS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 코드가 직접 만들지 않는 결과 폴더
mkdir -p results/{blend,ease,cf_blend,text_emb,sasrec_tune,ease_var,nest,gru4rec,cease,item_calib,tail_nbr,pair_emb,covers,llm_attr,bpers,trans_probe2,rerank3,plrnn} \
         submissions/{cache,pending,submitted}

# 단계 실행: FROM보다 앞이거나 UNTIL보다 뒤이거나 이미 끝난 단계는 건너뛴다
stage() {
  local n=$1; shift
  if (( n < FROM || n > UNTIL )) || [[ -f results/final_stage$n.done ]]; then echo "== 단계 $n 건너뜀"; return; fi
  echo "== 단계 $n 시작 $(date '+%F %T')"
  "$@"
  touch results/final_stage$n.done
  echo "== 단계 $n 끝 $(date '+%F %T')"
}

# 뒤에서 띄운 작업을 모두 기다리고, 하나라도 실패하면 멈춘다
wait_all() {
  local p rc=0
  for p in "$@"; do wait "$p" || rc=1; done
  return $rc
}

# 1. 사전학습 모델 산출물: 표지 이미지 수집과 SigLIP embedding, Qwen3 텍스트 embedding과 이웃, Qwen2.5 책 속성
s1() {
  $X experiments.cover_emb fetch results/covers
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.cover_emb embed results/covers siglip
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.text_emb embed results/text_emb
  FOLDS=12346 $X experiments.text_emb knn results/text_emb
  # LLM 속성은 results/llm_attr/raw_*.jsonl이 있으면 그대로 쓰고, 없으면 GPU 두 장에 책을 반씩 나눠 뽑는다
  if ! ls results/llm_attr/raw_*.jsonl > /dev/null 2>&1; then
    CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.llm_attr extract 0 2 & local a=$!
    CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.llm_attr extract 1 2 & local b=$!
    wait_all $a $b
  fi
  $X experiments.llm_attr merge
}

# 2. CPU base 모델 상위 100권: fold 1, 2, 3, 4, 6과 fold0(test)
s2() {
  FOLDS=12346 $X experiments.blend trans results/blend          # 2-hop transition
  FOLDS=12346 $X experiments.ease train results/ease 100        # EASE λ 100
  FOLDS=12346 $X experiments.cf_blend cands results/cf_blend    # RP3beta, ItemKNN
  $X submissions.fold0_base                                     # 위 넷과 텍스트 이웃의 fold0 판
}

# 3. GPU base 모델: SASRec 세 판, 둥지 SASRec, GRU4Rec, 전체 이력 EASE (seed 0-2)
s3() {
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.ease_var tune results/ease_var
  FOLDS=123460 NAMES=ease_all CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.ease_var out results/ease_var
  # GPU A: fold5_best와 A2(p14_a2) SASRec, GPU B: p17_a2s, 시간 간격 판(p101_tg), 둥지 SASRec
  (
    for k in 0 1 2 3 4 6; do for s in 0 1 2; do
      FOLDS=$k SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_tune train results/sasrec_tune fold5_best p14_a2
    done; done
    for k in 0 1 2 3 4; do
      FOLDS=$k CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.gru4rec out results/gru4rec g512_d5
    done
  ) & local a=$!
  (
    for k in 0 1 2 3 4; do for s in 0 1 2; do
      SPLIT=1 FOLDS=$k SEED=$s CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.sasrec_tune train results/sasrec_tune p17_a2s
      TG_MODE=g4 FOLDS=$k SEED=$s CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.sasrec_tune train results/sasrec_tune p101_tg
      SEED=$s CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.nest_model train results/nest $k 1
      SEED=$s NOPOP=1 $X experiments.nest_model books results/nest $k
    done; done
  ) & local b=$!
  wait_all $a $b
}

# 4. fold 5, 7로 고르는 값: 꼬리 이웃 설정, CSLS 텍스트 이웃, CEASE tag 가중(하이퍼파라미터 탐색 포함)
s4() {
  OMP_NUM_THREADS=16 $X experiments.tail_nbr grid
  CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.hub_emb results/pair_emb save
  local C="$X experiments.cease" O=results/cease
  $C tags $O
  CUDA_VISIBLE_DEVICES=$GPU_A OMP_NUM_THREADS=24 $C wide $O
  for ch in author,genre,year series,character publisher,franchise pages,servol; do
    CH=$ch CUDA_VISIBLE_DEVICES=$GPU_A $C grid $O
  done
  CUDA_VISIBLE_DEVICES=$GPU_A $C comb $O
  CUDA_VISIBLE_DEVICES=$GPU_A $C fold7 $O
  CUDA_VISIBLE_DEVICES=$GPU_A $C out $O
  CUDA_VISIBLE_DEVICES=$GPU_A $C gwide $O
}

# 5. 후보 표 cand{k}.pkl과 feature 묶음. fold 6은 ical 참조에 쓰는 열까지만 만든다
s5() {
  for k in 0 1 2 3 4 6; do
    FOLDS=$k SAS=fold5_best $R build $RR             # 후보 풀과 행 순서(모든 열보다 먼저)
    FOLDS=$k $R ctx $RR                              # model item user pair 묶음
    FOLDS=$k $R prev $RR                             # prev 묶음
    FOLDS=$k $R trans $RR                            # trans, cmp 묶음
    FOLDS=$k FEAT=ease_all $R feat $RR               # eall 묶음
    FOLDS=$k FEAT=sas14 SAS14=p14_a2 $R feat $RR     # sas14 묶음
    FOLDS=$k CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.ease_var full $RR
    FOLDS=$k $R efull $RR                            # 후보 전체 EASE 원점수
  done
  for k in 0 1 2 3 4; do
    FOLDS=$k $X experiments.bpers feat $RR           # 묶음 단위 관심 지속 bpa bpb bpc bpd
    FOLDS=$k LLM_MERGE=0 $R llm $RR                  # LLM 속성 lser lgen lfr lmisc
    FOLDS=$k $R llm_rule $RR                         # 규칙 대조군 lrule
    FOLDS=$k KEY=llm $R llm2 $RR                     # lser2
    FOLDS=$k KEY=stem $R llm2 $RR                    # lstem
    FOLDS=$k $R ugap $RR                             # 간격 분포 ugapx
    FOLDS=$k FEAT=sas17,sas17a SAS17=p17_a2s $R feat $RR
    FOLDS=$k $R img $RR                              # 표지 cosine
    FOLDS=$k FEAT=nest NEST=a1_r1 $R feat $RR        # 둥지 SASRec
    FOLDS=$k $R cfull $RR                            # 후보 전체 RP3beta, ItemKNN, transition 원점수
    FOLDS=$k CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.cease full results/cease
    FOLDS=$k $R cefull $RR                           # 후보 전체 CEASE 원점수
    for c in anext lead ptail mhit serpath; do       # 다음 출간작, 선도자, 시점 인기, 다중 출발점(coc 포함), 독서 경로
      FOLDS=$k $R $c $RR
    done
    FOLDS=$k FEAT=tg TG=p101_tg $R feat $RR          # 시간 간격 SASRec
  done
}

# 6. 학습 fold 1-4의 REST 묶음(gru a2full a2fs upop csls ctail ical). ical 참조는 fold 3, 4, 6
s6() {
  FOLDS=1234 $R upop $RR
  FOLDS=1234 $R csls $RR
  FOLDS=1234 $R ctail $RR
  for j in 3 4 6; do FOLDS=$j $X experiments.item_calib refs $RR; done
  $X experiments.item_calib select
  FOLDS=1234 $R ical $RR
  FOLDS=1234 FEAT=gru GRU=g512_d5 $R feat $RR
  for k in 1 2 3 4; do for s in 0 1 2; do
    FOLDS=$k SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.sasrec_tune full results/sasrec_tune $RR
  done; done
  FOLDS=1234 $R a2full $RR
}

# 7. GBDT reranker nestl100sp seed 0-11 제출 학습(fold 1, 2, 4). 반복 수는 submissions/member_rerank.py MEMBERS
s7() {
  for s in 0 1 2 3 4 5 6 7 8 9 10 11; do
    SEED=$s OMP_NUM_THREADS=24 $X submissions.member_rerank nestl100sp
  done
}

# 8. test 후보 표의 REST 묶음(cand0_side_rest_cpu.pkl, cand0_side_rest_gpu.pkl)
s8() {
  $X experiments.restsub cols $RR 0 cpu
  for s in 0 1 2; do
    FOLDS=0 SEED=$s CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.restsub a2 $RR results/sasrec_tune
  done
  $X experiments.restsub cols $RR 0 gpu
}

# 9. PLR 신경망 세 판(fold 1, 2, 3, 4)을 GPU 두 장에 나눠 학습하고 GBDT와 섞는다
s9() {
  ( CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.plrsub train $RR plr 0,1,2 6 1234 &&
    CUDA_VISIBLE_DEVICES=$GPU_A $X experiments.restsub train $RR plrrestwide 0,1,2 5 1234 ) & local a=$!
  ( CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.plrsub train $RR plr 3,4,5 6 1234 &&
    CUDA_VISIBLE_DEVICES=$GPU_B $X experiments.wdsub train $RR plrrestwd 120,121,122 6 1234 ) & local b=$!
  wait_all $a $b
  # 블렌드 구성(신경망 세 판, 신경망 가중 0.6)은 fold2 A에서 고른 값이다(run_search.sh 13절, c4는 weight decay 0.1 판 plrrestwd)
  cp config/judge_set.json results/plrnn/judge_set.json
  $X experiments.wdsub blend results/plrnn/judge_set.json nnmix4t1234 1234
  sha256sum submissions/pending/nnmix4t1234_avg.csv
}

stage 1 s1
stage 2 s2
stage 3 s3
stage 4 s4
stage 5 s5
stage 6 s6
stage 7 s7
stage 8 s8
stage 9 s9
echo "완료: submissions/pending/nnmix4t1234_avg.csv"
