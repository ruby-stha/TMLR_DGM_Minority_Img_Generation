#!/bin/bash -l
# DiME interventional (random_z) generation on Co-occurrence MNIST (S = 200, scale = 2), targets test_maj and
# test_min_subset0-2. The classifiers are trained with train_cls.py on the diffusion model's own split or on 
# the balanced split.

SEED=42
DM_RUN_DIR=run_logs/uncond_DM_results/Cooccurrence1x2/0.95_seed${SEED}
LBL1_CLS_DIR=../logs/cls_latent_opt/<lbl1_run_dir>
LBL2_CLS_DIR=../logs/cls_latent_opt/<lbl2_run_dir>
OUT_DIR=$DM_RUN_DIR/dime_random_z_resp200_S200_scale2

PARTS=()
for PART in 0 1 2 3; do
    GROUP=$([ $PART = 0 ] && echo maj || echo min_subset$((PART - 1)))
    python main_dime_cooc.py --dm_run_dir $DM_RUN_DIR --lbl1_cls_dir $LBL1_CLS_DIR --lbl2_cls_dir $LBL2_CLS_DIR \
        --mode random_z --timestep_respacing 200 --start_step 200 --classifier_scale 2 \
        --groups $GROUP --seed $((SEED * 10 + PART)) --out_dir ${OUT_DIR}_part${PART}
    PARTS+=(${OUT_DIR}_part${PART})
done
python merge_dime_parts.py $OUT_DIR "${PARTS[@]}"
