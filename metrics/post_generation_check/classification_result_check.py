import sys
sys.path.append(".")
import torch
import argparse
import torch.nn as nn
from torchvision import transforms
from models.VAE.VAEModel.VAEMain import VAEMain
from utils.main_utils import get_config_from_file
from data.cmnist import CMNIST
from data.mimic import MIMIC_Generated
from torch.utils.data import DataLoader

class MLP(nn.Module):
    def __init__(self, latent_dim, num_classes = 10):
        super(MLP, self).__init__()
        self.classifier = nn.Linear(latent_dim, num_classes)
        
    def forward(self, z):
        return self.classifier(z)

parser = argparse.ArgumentParser()   
parser.add_argument('--config', '-c',
                        dest="filename",
                        metavar='FILE',
                        help='path to the config file',
                        default='./metrics/configs/cmnist.yaml')
parser.add_argument('--data_path', '-dp', nargs='+', required=True)
args = parser.parse_args()
config= get_config_from_file(args)
lbl1_feature_ckpt_path = config['test_checkpoints']['vae_from_lbl1']
lbl2_feature_ckpt_path = config['test_checkpoints']['vae_from_lbl2']
lbl1_cls_ckpt_path = config['test_checkpoints']['lbl1_cls']
lbl2_cls_ckpt_path = config['test_checkpoints']['lbl2_cls']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dataset_name = config["data_params"]["dataset_name"]
if dataset_name == 'cmnist':
    img_size = 28
    transform_to_apply = transforms.Compose([
                            transforms.CenterCrop(img_size), 
                            transforms.ToTensor(), 
                            transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
elif dataset_name == 'mimic':
    img_size = int(str(args.filename).split("_")[-1].split(".")[0])
    transform_to_apply = transforms.Compose([
                            transforms.Resize((img_size, img_size)),
                            transforms.ToTensor(), 
                            transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])


lbl1_vae_model = VAEMain(**config['vae_cls_params']).to(device)
lbl1_best_model = torch.load(lbl1_feature_ckpt_path)
lbl1_vae_model.load_state_dict(lbl1_best_model)
for param in lbl1_vae_model.parameters():
    param.requires_grad = False
lbl1_vae_model.eval()

lbl2_vae_model = VAEMain(**config['vae_cls_params']).to(device)
lbl2_best_model = torch.load(lbl2_feature_ckpt_path)
lbl2_vae_model.load_state_dict(lbl2_best_model)
for param in lbl2_vae_model.parameters():
    param.requires_grad = False
lbl2_vae_model.eval()


latent_dim = config['vae_cls_params']['latent_dim']
n_classes=config['vae_cls_params']['n_classes']
lbl1_cls_model = MLP(latent_dim, n_classes).to(device)
lbl1_cls_model.load_state_dict(torch.load(lbl1_cls_ckpt_path))
for param in lbl1_cls_model.parameters():
    param.requires_grad = False
lbl1_cls_model.eval()


lbl2_cls_model = MLP(latent_dim, n_classes).to(device)
lbl2_cls_model.load_state_dict(torch.load(lbl2_cls_ckpt_path))
for param in lbl2_cls_model.parameters():
    param.requires_grad = False
lbl2_cls_model.eval()

data_path = args.data_path


for ii, each_path in enumerate(data_path):
    print("Path: ", each_path)
    if dataset_name == "cmnist":
        test_dataset = CMNIST(each_path, ip_transforms=transform_to_apply)
    elif dataset_name == "mimic":
        test_dataset = MIMIC_Generated(each_path, transform_to_apply, True)

    test_dl = DataLoader(
            test_dataset,
            batch_size=128,
            shuffle=False,
            num_workers=2,
            drop_last=False
        )
    all_counts = 0
    all_maj_count = 0
    all_min_count = 0
    majority_both_correctly_classified = 0
    majority_lbl1_correctly_classified = 0
    majority_lbl2_correctly_classified = 0
    minority_both_correctly_classified = 0
    minority_lbl1_correctly_classified = 0
    minority_lbl2_correctly_classified = 0

    for batch_idx, (img, [lbl1, lbl2]) in enumerate(test_dl): 
        all_counts+=len(lbl1)
        img = img.to(device)
        lbl1 = lbl1.to(device)
        lbl2 = lbl2.to(device)

        lbl1_encodings, _ = lbl1_vae_model.encoder(img)
        lbl2_encodings, _ = lbl2_vae_model.encoder(img)

        lbl1_cls_output = lbl1_cls_model(lbl1_encodings).to(device)
        lbl2_cls_output = lbl2_cls_model(lbl2_encodings).to(device)

        lbl1_probs = nn.functional.softmax(lbl1_cls_output, dim=1)
        lbl2_probs = nn.functional.softmax(lbl2_cls_output, dim=1)

        lbl1_pred = torch.argmax(lbl1_cls_output,1)
        lbl2_pred = torch.argmax(lbl2_cls_output,1)

        # Conditions
        lbl1_eq_lbl1pred = lbl1 == lbl1_pred
        lbl2_eq_lbl2pred = lbl2 == lbl2_pred
        both_eq = lbl1_eq_lbl1pred & lbl2_eq_lbl2pred
        lbl1_eq_lbl2 = lbl1 == lbl2
        lbl1_ne_lbl2 = lbl1 != lbl2

        # Counts for cases where lbl1 == lbl2, majority
        all_maj_count+=torch.sum(lbl1_eq_lbl2).item()
        majority_lbl1_correctly_classified += torch.sum(lbl1_eq_lbl1pred & lbl1_eq_lbl2).item()
        majority_lbl2_correctly_classified += torch.sum(lbl2_eq_lbl2pred & lbl1_eq_lbl2).item()
        majority_both_correctly_classified += torch.sum(both_eq & lbl1_eq_lbl2).item()

        # Counts for cases where lbl1 != lbl2, minority
        all_min_count+=torch.sum(lbl1_ne_lbl2).item()
        minority_lbl1_correctly_classified += torch.sum(lbl1_eq_lbl1pred & lbl1_ne_lbl2).item()
        minority_lbl2_correctly_classified += torch.sum(lbl2_eq_lbl2pred & lbl1_ne_lbl2).item()
        minority_both_correctly_classified += torch.sum(both_eq & lbl1_ne_lbl2).item()

    print("All File Counts: ", all_counts)
    print("Maj count: ", all_maj_count)
    print("Min count: ", all_min_count)
    if all_maj_count > 0:
        print("Majority Both Correctly Classified Counts: ", majority_both_correctly_classified/all_maj_count)
        print("Majority lbl1 Correctly Classified Counts: ", majority_lbl1_correctly_classified/all_maj_count)
        print("Majority lbl2 Correctly Classified Counts: ", majority_lbl2_correctly_classified/all_maj_count)
    if all_min_count > 0:
        print("Minority Both Correctly Classified Counts: ", minority_both_correctly_classified/all_min_count)
        print("Minority lbl1 Correctly Classified Counts: ", minority_lbl1_correctly_classified/all_min_count)
        print("Minority lbl2 Correctly Classified Counts: ", minority_lbl2_correctly_classified/all_min_count)
    
    print("=================================================")