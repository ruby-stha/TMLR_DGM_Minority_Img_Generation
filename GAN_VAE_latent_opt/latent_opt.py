"""This file contains the code to do latent optimizaton with GAN and VAE"""

from models.dcgan_models import Generator
import torch
import argparse
from pathlib import Path
from data.cmnist import CMNIST
from torch.utils.data import DataLoader
import os
import json
import yaml
import torchvision.transforms as transforms
import shutil
import sys
from main_utils import get_data_and_model
from classification.MLP import MLP
from torchvision.utils import save_image

def rescale(image):
    return (image - image.min()) / (image.max() - image.min())

def setup_data_dict(dataloader, sample_category):
    label_dict = defaultdict(list)
    print(len(dataloader))
    # Iterate over the dataloader
    for img, [lbl1, lbl2] in dataloader:
        if lbl1 == lbl2:
            key = (lbl1.item(), lbl2.item())
            label_dict[key].append(img)
        else:
            if sample_category=='same_digit':
                label_dict[lbl1.item()].append(img)
            else:
                label_dict[lbl2.item()].append(img)
    return label_dict


def get_next_sample(data_dict, target_lbl1, target_lbl2, sample_category):
    if sample_category == 'same_digit':
        each = target_lbl1
    else:
        each = target_lbl2
    
    if target_lbl1.item() == target_lbl2.item(): #to generate = majority
        img_list = data_dict[each.item()]
    else: #to generate = minority
        img_list = data_dict[(each.item(),each.item())]
    img_each = copy.deepcopy(random.choice(img_list)) #sampling with replacement
    return img_each


def generate_optimized_data (G, output_dir, hidden_dim, lbl1_classifier_encoder, lbl1_classifier_layer, lbl2_classifier_encoder, lbl2_classifier_layer, dataset, lr, no_of_optim_steps, no_of_images_to_generate, device, n_classes, model_type, dataloader, sample_category):
    majority_both_success_count = 0
    minority_both_success_count = 0
    
    majority_lbl1_success_count = 0
    minority_lbl1_success_count = 0
    
    majority_lbl2_success_count = 0
    minority_lbl2_success_count = 0
    
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    if dataset == 'cmnist':
        transform = transforms.CenterCrop(28)

    if dataloader and model_type == 'VAE':
        encoder = G.encoder
        dataloader_iter = iter(dataloader)
        data_dict = setup_data_dict(dataloader, sample_category)
    
    if model_type == 'VAE':
        G = G.decoder

    atleast_one_success_count = 0
    total_count = no_of_images_to_generate * no_of_optim_steps
    no_of_successful_steps = 0
    images_to_save = no_of_images_to_generate
    
    stat_file = os.path.join(output_dir, "stat.txt")

    while images_to_save > 0:
        
        lbl2_label  = torch.linspace(0, n_classes-1, n_classes, device=device).view(1,n_classes)
        lbl2_label = torch.repeat_interleave(lbl2_label, n_classes, 0)
        lbl1_label = torch.linspace(0, n_classes-1, n_classes, device=device).view(n_classes,1)
        lbl1_label = torch.repeat_interleave(lbl1_label, n_classes, 1)
        labels_eval = torch.cat((lbl1_label.view(n_classes*n_classes,1),lbl2_label.view(n_classes*n_classes,1)), dim=1)
        
        for target_labels in labels_eval:
            best_confidence = 0
            atleast_one_lbl1_success = False
            atleast_one_lbl2_success = False
            atleast_one_both_success = False
            
            target_lbl1_label = torch.LongTensor([target_labels[0].item()]).to(device)
            target_lbl2_label = torch.LongTensor([target_labels[1].item()]).to(device)
        
            dz = torch.randn((1, hidden_dim), requires_grad=True, device=device)
            dz.data *= 0.01
        
            optimizer = torch.optim.Adam([dz], lr=lr)
            if dataloader:
                x = get_next_sample(data_dict, target_lbl1_label, target_lbl2_label, sample_category)
                x = x.to(device)
                z_init, _  = encoder(x.detach())
            else:
                z_init = torch.randn([1, hidden_dim], device=device)
            img_init = G (z_init.detach())
            if dataset == 'cmnist':
                img_init = transform(img_init)
        
            Path(os.path.join(output_dir, "images", f"{images_to_save}")).mkdir(exist_ok=True, parents=True)
            Path(os.path.join(output_dir, "images", "for_fid_calculation")).mkdir(exist_ok=True, parents=True)

            lbl1_prediction = lbl1_classifier_layer(lbl1_classifier_encoder(img_init)[2]) if model_type == "GAN" else lbl1_classifier_layer(z_init)
            lbl1_predicted_label = torch.argmax(lbl1_prediction, dim=1).item()
            
            lbl2_prediction = lbl2_classifier_layer(lbl2_classifier_encoder(img_init)[2]) if model_type == "GAN" else lbl2_classifier_layer(z_init)
            lbl2_prediction_label = torch.argmax(lbl2_prediction, dim = 1).item()
        
            init_img_save_path = os.path.join (output_dir, "images", f"{images_to_save}", f"init_lbl1_predicted_label_{lbl1_predicted_label}_target_lbl1_label_{target_lbl1_label.item()}_init_lbl2_predicted_label_{lbl2_prediction_label}_target_lbl2_label_{target_lbl2_label.item()}.png")
            img_init_ = rescale (img_init)
            save_image(img_init_, init_img_save_path)
            z_curr = torch.clone(z_init.detach())
            confidence_arr = []
        
            for opt_idx in range(no_of_optim_steps):
                optimizer.zero_grad()
                z_curr = z_init.detach() + dz
                
                curr_img = G(z_curr)
                if dataset == 'cmnist':
                    curr_img = transform (curr_img)
                
                lbl1_prediction = lbl1_classifier_layer(lbl1_classifier_encoder(curr_img)[2]) if model_type == "GAN" else lbl1_classifier_layer(z_curr)
                lbl1_predicted_label = torch.argmax(lbl1_prediction, dim=1).item()
                
                lbl2_prediction = lbl2_classifier_layer(lbl2_classifier_encoder(curr_img)[2]) if model_type == "GAN" else lbl2_classifier_layer(z_curr)
                lbl2_predicted_label = torch.argmax(lbl2_prediction, dim=1).item()
                
                target_lbl1_loss = criterion (lbl1_prediction, target_lbl1_label)
                target_lbl2_loss = criterion (lbl2_prediction, target_lbl2_label)
                
                loss = target_lbl1_loss + target_lbl2_loss
                loss.backward()
                optimizer.step()
                
                curr_img_save_path = os.path.join (output_dir, "images", f"{images_to_save}", f"curr_optim_step_{opt_idx}_predicted_lbl1_label_{lbl1_predicted_label}_target_lbl1_label_{target_lbl1_label.item()}_predicted_lbl2_labels_{lbl2_predicted_label}_target_lbl2_label_{target_lbl2_label.item()}.png")
                curr_img = rescale(curr_img)
                
                lbl1_prediction_probs = torch.softmax(lbl1_prediction, dim = 1).squeeze()
                lbl2_prediction_probs = torch.softmax(lbl2_prediction, dim = 1).squeeze()
                curr_confidence = min (lbl1_prediction_probs[lbl1_predicted_label].item(), lbl2_prediction_probs[lbl2_predicted_label].item())
                confidence_arr.append(curr_confidence)
                
                if  target_lbl1_label == lbl1_predicted_label and target_lbl2_label == lbl2_predicted_label and curr_confidence >= best_confidence:
                    best_confidence = curr_confidence        
                    fid_img_save_path = os.path.join (output_dir, "images", "for_fid_calculation", f"{images_to_save}_{target_lbl1_label.item()}_{target_lbl2_label.item()}.png")
                    save_image (curr_img, fid_img_save_path)
                    try:
                        with open(stat_file, "a") as myfile:
                            myfile.write(f"{curr_img_save_path}\n")
                    except:
                        print(f"Exception occured, for record at: {curr_img_save_path}")
                    atleast_one_both_success = True
                    if target_lbl1_label == target_lbl2_label:
                        majority_both_success_count += 1
                    else:
                        minority_both_success_count += 1
                        
                if target_lbl1_label == lbl1_predicted_label and not atleast_one_lbl1_success:
                    atleast_one_lbl1_success = True
                    if target_lbl1_label == target_lbl2_label:
                        majority_lbl1_success_count += 1
                    else:
                        minority_lbl1_success_count += 1
                        
                if target_lbl2_label == lbl2_predicted_label and not atleast_one_lbl2_success:
                    atleast_one_lbl2_success = True
                    if target_lbl1_label == target_lbl2_label:
                        majority_lbl2_success_count += 1
                    else:
                        minority_lbl2_success_count += 1
            
            if not atleast_one_both_success:
                fid_img_save_path = os.path.join (output_dir, "images" ,"for_fid_calculation", f"_{images_to_save}_{target_lbl1_label.item()}_{target_lbl2_label.item()}.png")
                save_image (curr_img, fid_img_save_path)
                
            images_to_save -= 1
                    
    try:        
        with open(stat_file, "a") as myfile:
            myfile.write(f"Majority both sucess count = {majority_both_success_count}\n")
            myfile.write(f"Minority both sucess count = {minority_both_success_count}\n\n")
            
            myfile.write(f"Majority lbl1 sucess count = {majority_lbl1_success_count}\n")
            myfile.write(f"Minority lbl1 sucess count = {minority_lbl1_success_count}\n\n")
            
            myfile.write(f"Majority lbl2 sucess count = {majority_lbl2_success_count}\n")
            myfile.write(f"Minority lbl2 sucess count = {minority_lbl2_success_count}\n\n")
            
            myfile.write(f"Total images = {no_of_images_to_generate}\n\n")
    except:
        print(f"Majority both sucess count = {majority_both_success_count}\n")
        print(f"Minority both sucess count = {minority_both_success_count}\n\n")
        print(f"Majority lbl1 sucess count = {majority_lbl1_success_count}\n")
        print(f"Minority lbl1 sucess count = {minority_lbl1_success_count}\n\n")
        print(f"Majority lbl2 sucess count = {majority_lbl2_success_count}\n")
        print(f"Minority lbl2 sucess count = {minority_lbl2_success_count}\n\n")
        print(f"Total images = {no_of_images_to_generate}\n\n")
            


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Latent Opt')
    parser.add_argument('--LR', type=float, default=0.05)
    parser.add_argument('--hidden_dim', type=int, default=100)
    parser.add_argument('--n_classes', type=int, required=True)
    parser.add_argument('--CF', type=bool, required=True, default=False)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--bias_ratio', required=True)
    parser.add_argument('--gen_chkpt_path', required=True)
    parser.add_argument('--exp_count', required=True)
    parser.add_argument('--dataset_name', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--no_of_images_to_generate', required=True, type=int)
    parser.add_argument('--no_of_optim_steps', type=int, default=100)
    parser.add_argument('--model_type', default="GAN", required=True)
    parser.add_argument('--log_dir', default="logs")
    parser.add_argument('--sample_category', type=str, default='same_color')
    parser.add_argument('--lbl1_classifier_config_path', required=True)
    parser.add_argument('--lbl2_classifier_config_path', required=True)
    parser.add_argument("--shared_latent", action="store_true", help="to indicate whether the generative\
        model and classifier share same space or not")

    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    hidden_dim = args.hidden_dim
    bias_ratio = f"_bias_{args.bias_ratio}_repeat_{args.exp_count}"
    output_dir = args.output_dir
    output_dir = f"{output_dir}_{bias_ratio}"
    output_dir = os.path.join(args.log_dir, output_dir)
    if args.shared_latent:
        output_dir = f"{output_dir}_shared_latent_space"

    if args.CF:
        output_dir = f"{output_dir}_{args.sample_category}"
        dataset = CMNIST(args.data_path)
        dataloader = DataLoader(dataset, args.batch_size, shuffle = True, pin_memory=True, drop_last=True, num_workers=2)

    model_type = args.model_type
    chk_point_path = args.gen_chkpt_path
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    shutil.copy ("GAN_VAE_latent_opt/latent_opt.py" , output_dir)
    
    if model_type == "VAE":
        shutil.copy(chk_point_path, output_dir)
        with open(chk_point_path, 'r') as file:
            try:
                config = yaml.safe_load(file)
            except yaml.YAMLError as exc:
                print(exc)
        _, vae_model, _  = get_data_and_model(config, device)
        G = vae_model
    else:
        G = Generator(hidden_dim)
        G.load_state_dict(torch.load(chk_point_path))
    G = G.to(device)
    G.eval()

    with open(os.path.join(output_dir, 'commandline_args.txt'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)
    shutil.copy(args.lbl1_classifier_config_path, output_dir)
    with open(args.lbl1_classifier_config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)

    n_classes = args.n_classes
    latent_dim = config['vae_cls_params']['latent_dim']

    _, lbl1_classifier_encoder, _ = get_data_and_model(config, device)
    lbl1_classifier_encoder.eval()
    lbl1_classifier_layer = MLP(latent_dim, n_classes).to(device)
    cls_path=config['test_checkpoints']['lbl1_cls']
    lbl1_classifier_layer.load_state_dict(torch.load(cls_path))
    lbl1_classifier_layer.eval()
    
    shutil.copy(args.lbl2_classifier_config_path, output_dir)
    with open(args.lbl2_classifier_config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    
    _, lbl2_classifier_encoder, _ = get_data_and_model(config, device)
    lbl2_classifier_encoder.eval()
    lbl2_classifier_layer = MLP(latent_dim, n_classes).to(device)
    cls_path=config['test_checkpoints']['lbl2_cls']
    lbl2_classifier_layer.load_state_dict(torch.load(cls_path))
    lbl2_classifier_layer.eval()

    generate_optimized_data (G, output_dir, hidden_dim, lbl1_classifier_encoder, lbl1_classifier_layer, lbl2_classifier_encoder, lbl2_classifier_layer, args.dataset_name, args.LR, args.no_of_optim_steps, args.no_of_images_to_generate, device, n_classes, model_type, dataloader, args.sample_category)
    
    