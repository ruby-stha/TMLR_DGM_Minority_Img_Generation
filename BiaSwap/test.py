from options import TestOptions
import data
import dgm_models
from evaluation import GroupEvaluator
from evaluation.simple_swapping_evaluator import SimpleSwappingEvaluator


opt = TestOptions().parse()
evaluators = SimpleSwappingEvaluator(opt)

model = dgm_models.create_model(opt)

if opt.dataset == 'cmnist':
    evaluators.evaluate(model, opt.bias_ratio, opt.run_id)
else:
    # Two options for MIMIC-CXR
    evaluators.evaluate_v_age(model, opt.bias_ratio, opt.run_id)
    # evaluators.evaluate_v_disease(model, opt.bias_ratio, opt.run_id)