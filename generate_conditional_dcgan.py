import torch
import matplotlib.pyplot as plt
import os 
from models.dcgan_models import Generator, CXRModel_Generator
from pathlib import Path
import pandas as pd
from torchvision.utils import save_image
import torchvision
import argparse
from utils.main_utils import resize_and_replace

def rescale(image):
    return (image - image.min()) / (image.max() - image.min())

def generate_data (generator, out_folder, hidden_dim, n_classes, n_labels, device, images_to_save = 250):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_labels = True

    generator = generator.to(device)
    for param in generator.parameters():
        param.requires_grad = False
    generator.eval()
    
    records =[]
    while images_to_save > 0:
        z_eval = torch.randn([4, hidden_dim], device=device)
        
        if use_labels:
            sup_label  = torch.linspace(0, n_classes-1, n_classes, device=device).view(1,n_classes)
            sup_label = torch.repeat_interleave(sup_label, n_classes, 0)
            main_label = torch.linspace(0, n_classes-1, n_classes, device=device).view(n_classes,1)
            main_label = torch.repeat_interleave(main_label, n_classes, 1)
            labels_eval = torch.cat((main_label.view(n_classes*n_classes,1),sup_label.view(n_classes*n_classes,1)), dim=1)
            z_eval = torch.cat((z_eval, labels_eval), dim=1)
            
        visualFake = generator(z_eval)
        visualFake = rescale(visualFake)
        
        for i in range (len(visualFake)):
            write_path = os.path.join (out_folder, f"{images_to_save}_{int(labels_eval[i][0].item())}_{int(labels_eval[i][1].item())}.png")
            save_image(visualFake[i],write_path)
            images_to_save -= 1

    print (f"Done writing images to {out_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Conditional Generation')
    parser.add_argument('--output_dir', type=str, default="")
    parser.add_argument("--n_labels", type=int, required=True, default=2)
    parser.add_argument("--n_classes", type=int, required=True, default=10)
    parser.add_argument("--hidden_dim", type=int, required=True, default=100)
    parser.add_argument("--dataset", required=True, default="cmnist")
    parser.add_argument("--model_ckpt", required=True, default="")
    args = parser.parse_args()
    
    if args.dataset == 'cmnist':
        G = Generator(args.hidden_dim + args.n_labels)
        rgb = True
        img_size = 28
    elif args.dataset == 'mimic':
        G = CXRModel_Generator(args.hidden_dim + args.n_labels, out_channels=1)
        rgb = False
        img_size = 64
    else:
        raise ValueError(f"Unknown dataset={args.dataset}") 
   
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    G.load_state_dict(torch.load(args.model_ckpt))
    G = G.to(device)
    
    Path(args.output_dir).mkdir(exist_ok=True, parents=True)
    generate_data (G, args.output_dir, args.hidden_dim, args.n_classes, args.n_labels, device, 25000)
    resize_and_replace(args.output_dir, img_size, rgb)
    print ("Done!")
    