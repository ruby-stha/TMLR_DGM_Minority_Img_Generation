#!/bin/bash
# Random and counterfactual generation with a conditional DM on Co-occurrence MNIST.

run_dir=${1:?pass a training run directory}

python generate_cooc.py "$run_dir" --ckpt ema_0.9999_090000 --parent_seed 55
