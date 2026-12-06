import os
import argparse
import torch
import torch.nn as nn
from utils.main_utils import get_data_and_model, get_config_from_file
from utils.utils_cls import Logger, log_args
from models.mlp import MLP
import argparse
from models.loss import LossComputer
import pickle
from sklearn.metrics import accuracy_score
from train_cls import majority_group_mask, unpack_batch


def test(device, vae_model, cls_model, criterion, test_dataset, test_dl, args, logger, n_groups, dataset_name):

    cls_model = cls_model.to(device)
    vae_model = vae_model.to(device)
    
    cls_model.eval()
    vae_model.eval()
    
    overall_preds = []
    overall_gts = []
    
    overall_min_preds = []
    overall_min_gts = []
    
    overall_maj_preds = []
    overall_maj_gts = []
    majority_mask = majority_group_mask(dataset_name, n_groups, device)

    if test_dataset is not None:
        test_loss_computer = LossComputer(
            criterion,
            n_groups=n_groups)

        with torch.set_grad_enabled(False):
            for batch_idx, batch in enumerate(test_dl):
                images, lbl1, lbl2, grp1, grp2 = unpack_batch(batch, dataset_name)
                x = images.to(device)
                y = None
                g = None
                if args.to_test == "lbl1":
                    y = torch.tensor(lbl1).to(device) 
                    g = torch.tensor(grp1).to(device)
                else:
                    y = torch.tensor(lbl2).to(device) 
                    g = torch.tensor(grp2).to(device)
                
                encodings, _ = vae_model.encoder(x)
                outputs = cls_model(encodings).to(device)
                loss_main = test_loss_computer.loss(outputs, y.long(), g)
                preds = (torch.argmax(outputs,1)).float()
                
                overall_preds.extend (preds.detach().cpu().tolist())
                overall_gts.extend (y.detach().cpu().tolist())
                
                # in co-occurrence MNIST the majority pairs have different digits, so lbl1 == lbl2 does not apply
                if dataset_name == "cooccurrence_1x2":
                    is_maj = majority_mask[grp1.to(device)]
                else:
                    is_maj = lbl1 == lbl2

                overall_min_preds.extend (preds[~is_maj].detach().cpu().tolist())
                overall_min_gts.extend (y[~is_maj].detach().cpu().tolist())
                
                overall_maj_preds.extend (preds[is_maj].detach().cpu().tolist())
                overall_maj_gts.extend (y[is_maj].detach().cpu().tolist())
                
            test_loss_computer.log_stats(logger)

        print (f"Avg Accuracy: {accuracy_score(overall_gts, overall_preds)}")
        print (f"Avg Minority Accuracy: {accuracy_score(overall_min_gts, overall_min_preds)}")
        print (f"Avg Majority Accuracy: {accuracy_score(overall_maj_gts, overall_maj_preds)}")

        logger.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--to_test', type=str, default="lbl1")
    parser.add_argument('--log_dir', default='')
    parser.add_argument('--config', '-c',
                            dest="filename",
                            metavar='FILE',
                            help='path to the config file',
                            default='run_config.yaml')
    

    args = parser.parse_args()

    config= get_config_from_file(args)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data, vae_model, _ = get_data_and_model(config, device)
    vae_model.eval()

    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    logger = Logger(os.path.join(args.log_dir, 'log.txt'), 'w')
    log_args(args, logger)

    test_dataset = data.test_dataset
    test_loader = data.test_dataloader()

    latent_dim = config['vae_cls_params']['latent_dim']
    n_classes=config['vae_cls_params']['n_classes']
    n_groups=config['vae_cls_params']['n_groups']

    img_channels = config['vae_cls_params']['data_channels']
    img_hw = config['vae_cls_params']['img_hw']
    cls_model = MLP(latent_dim, n_classes, noise_std=config['vae_cls_params'].get('cls_noise_std', 0.1)).to(device)

    cls_path=config['test_checkpoints'][f'{args.to_test}_cls']
    cls_model.load_state_dict(torch.load(cls_path))
    cls_model.eval()

    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    test(device, vae_model, cls_model, criterion, test_dataset, test_loader, args, logger, n_groups,
         config['data_params']['dataset_name'])

if __name__ == "__main__":
    main()
