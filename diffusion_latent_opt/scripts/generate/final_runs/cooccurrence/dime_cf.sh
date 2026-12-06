#!/bin/bash -l
# DiME counterfactual generation on Co-occurrence MNIST (S = 80, scale = 10), targets test_maj and test_min_subset0-2.
# The classifiers are trained with train_cls.py (training_mode lbl1 and lbl2), either on the diffusion model's 
# own split or on the balanced split; we report both in paper.

DM_RUN_DIR=run_logs/uncond_DM_results/Cooccurrence1x2/<correlation_strength>_seed<s>
LBL1_CLS_DIR=../logs/cls_latent_opt/<lbl1_run_dir>
LBL2_CLS_DIR=../logs/cls_latent_opt/<lbl2_run_dir>

for MODE in same_digit1_change_digit2 same_digit2_change_digit1; do
    python main_dime_cooc.py --dm_run_dir $DM_RUN_DIR --lbl1_cls_dir $LBL1_CLS_DIR --lbl2_cls_dir $LBL2_CLS_DIR \
        --mode $MODE --timestep_respacing 200 --start_step 80 --classifier_scale 10 \
        --out_dir $DM_RUN_DIR/dime_${MODE}_resp200_S80_scale10
done
