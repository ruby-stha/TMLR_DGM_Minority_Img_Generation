import os
import torchvision.transforms as transforms
from PIL import Image
from evaluation import BaseEvaluator
from data.base_dataset import get_transform
import util
import matplotlib.pyplot as plt
import torch
import glob
import random
from itertools import cycle, islice

class SimpleSwappingEvaluator(BaseEvaluator):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        # parser.add_argument("--input_structure_image", required=True, type=str)
        # parser.add_argument("--input_texture_image", required=True, type=str)
        parser.add_argument("--texture_mix_alphas", type=float, nargs='+',
                            default=[1.0],
                            help="Performs interpolation of the texture image."
                            "If set to 1.0, it performs full swapping."
                            "If set to 0.0, it performs direct reconstruction"
                            )
        
        opt, _ = parser.parse_known_args()
        dataroot = os.path.dirname(opt.input_structure_image)
        
        parser.set_defaults(dataroot=dataroot, dataset_mode="imagefolder")
        
        return parser
    
    def load_image(self, path):
        path = os.path.expanduser(path)
        img = Image.open(path)
        transform = get_transform(self.opt)
        tensor = transform(img).unsqueeze(0)
        return tensor
    
    def evaluate_backup(self, model, dataset, nsteps=None):
        structure_image = self.load_image(self.opt.input_structure_image)
        texture_image = self.load_image(self.opt.input_texture_image)
        os.makedirs(self.output_dir(), exist_ok=True)
        
        structure_code, source_texture_code = model(
            structure_image, command="encode")
        target_structure_code, target_texture_code = model(texture_image, command="encode")

        alphas = self.opt.texture_mix_alphas
        x=["zero_texture", "recons", "mix"]
        for each in x:
            os.makedirs(self.output_dir()+f"/{each}", exist_ok=True)
            for alpha in alphas:
                zeros_channels = torch.zeros(1, 5, 16, 16).cuda()
                intd1=util.visualize_spatial_code(structure_code)
                layout1 = util.resize2d_tensor(intd1, structure_image)
                layout1 = layout1.cpu().numpy().transpose([0, 2, 3, 1]).squeeze(0)
                intd2=util.visualize_spatial_code(target_structure_code)
                layout2 = util.resize2d_tensor(intd2, texture_image)
                layout2 = layout2.cpu().numpy().transpose([0, 2, 3, 1]).squeeze(0)
                ###
                if each == "recons":
                    output_image1 = model(structure_code, source_texture_code, command="decode")
                    output_image2 = model(target_structure_code, target_texture_code, command="decode")
                elif each == "zero_texture":
                    output_image1 = model(structure_code, torch.zeros_like(source_texture_code), command="decode")
                    output_image2 = model(target_structure_code, torch.zeros_like(target_texture_code), command="decode")                    
                elif each == "mix":
                    output_image1 = model(structure_code, target_texture_code, command="decode")
                    output_image2 = model(target_structure_code, source_texture_code, command="decode")
                
                output_image1 = transforms.ToPILImage()(
                    (output_image1[0].clamp(-1.0, 1.0) + 1.0) * 0.5)
                
                output_image2 = transforms.ToPILImage()(
                    (output_image2[0].clamp(-1.0, 1.0) + 1.0) * 0.5)
                
                output_name = "%s_%s_%.2f.png" % (
                    os.path.splitext(os.path.basename(self.opt.input_structure_image))[0],
                    os.path.splitext(os.path.basename(self.opt.input_texture_image))[0],
                    alpha
                )

                output_path = os.path.join(self.output_dir()+f"/{each}", output_name)

                # Create a figure and axes
                fig, axs = plt.subplots(1, 6)

                # Display the images on the axes
                axs[0].imshow(Image.open(self.opt.input_structure_image))
                axs[0].axis('off')  # Turn off the axis labels
                axs[1].imshow(Image.open(self.opt.input_texture_image))
                axs[1].axis('off')
                axs[2].imshow(layout1)
                axs[2].axis('off')
                axs[3].imshow(layout2)
                axs[3].axis('off')
                axs[4].imshow(output_image1)
                axs[4].axis('off')
                axs[5].imshow(output_image2)
                axs[5].axis('off')
                print(output_path)
                plt.savefig(output_path, bbox_inches='tight', pad_inches=0)

        return {}


    def evaluate(self, model, bias_ratio, run_id):
        all_counts = []
        core= [0,1,2,3,4,5,6,7,8,9]
        per_class_count = 2250 # for 250 subgroups per class #225
        op_dir = f"BiaSwap/generations/Run_250_per_group_latest/{bias_ratio}/Run_{run_id}"
        os.makedirs(op_dir, exist_ok=True)
        resize_transform = transforms.Resize((28, 28))
        index=0
        with torch.no_grad():
            minority_dataroot = f"/shared/datasets/cmnist/{bias_ratio}/train/conflict/"
            majority_dataroot = f"/shared/datasets/cmnist/{bias_ratio}/train/align/"
            for each in core:
                counts = [0,0,0,0,0,0,0,0,0,0]
                spurious = core.copy()
                spurious.remove(each)
                print("========>",each)
                structure_images = glob.glob(os.path.join(majority_dataroot, str(each), f"*_{each}_{each}.png"))
                structure_images = random.sample(structure_images, per_class_count)
                spurious = list(islice(cycle(spurious), len(structure_images)))
                for id, core_img in enumerate(structure_images):
                    structure1=self.load_image(core_img).cuda()
                    index+=1
                    counts[spurious[id]]+=1
                    pattern = os.path.join(minority_dataroot, str(each), f"*_{each}_{spurious[id]}.png")
                    style_images = glob.glob(pattern)
                    if len(style_images)==0:
                        # print(f"-------{index}-------")
                        pattern = os.path.join(majority_dataroot, str(spurious[id]), f"*_{spurious[id]}_{spurious[id]}.png")
                        style_images = glob.glob(pattern)
                    random_style_image=random.sample(style_images, 1)[0]
                    texture1=self.load_image(random_style_image).cuda()

                    structure_code, source_texture_code = model(structure1, command="encode")
                    target_structure_code, target_texture_code = model(texture1, command="encode")

                    output_image1 = model(structure_code.cuda(), target_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image1.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(op_dir,f"g_{index}_{each}_{spurious[id]}.png"))

                    # Recons analysis
                    # recon1 = model(structure_code, torch.zeros_like(source_texture_code), command="decode")
                    # recon2 = model(torch.zeros_like(target_structure_code), target_texture_code, command="decode")
                    # pil_image1 = transforms.ToPILImage()(torch.from_numpy(recon1.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    # pil_image2 = transforms.ToPILImage()(torch.from_numpy(recon2.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    # recon_img_1 = resize_transform(pil_image1)
                    # recon_img_2 = resize_transform(pil_image2)
                    # recon_img_1.save(os.path.join(op_dir_recon,f"recon1_{index}_{each}_{spurious[id]}.png"))
                    # recon_img_2.save(os.path.join(op_dir_recon,f"recon2_{index}_{each}_{spurious[id]}.png"))

                    
                all_counts.append(counts)
        print(all_counts)
        print("Done!")

    def evaluate_v_age(self, model, bias_ratio, run_id):
        all_counts = []
        spur= [0, 1]
        per_class_count = [6250, 4800]
        op_dir = f"BiaSwap/generations_mimic/v_age/{bias_ratio}/Run_{run_id}"
        recons_dir = f"BiaSwap/recons_mimic/v_age/{bias_ratio}/Run_{run_id}"
        os.makedirs(op_dir, exist_ok=True)
        os.makedirs(recons_dir, exist_ok=True)
        resize_transform = transforms.CenterCrop(224)
        index=0
        with torch.no_grad(): 
            minority_dataroot = f"/shared/datasets/mimic_biaswap_256/v_age/{bias_ratio}/files/preproc_256x256/train/conflict"
            majority_dataroot = f"/shared/datasets/mimic_biaswap_256/v_age/{bias_ratio}/files/preproc_256x256/train/align"
            for each in spur:
                counts = [0,0]
                core = spur.copy()
                core.remove(each)
                print("========>",each)
                structure_images = glob.glob(os.path.join(majority_dataroot, str(each), f"*_{each}_{each}.png"))
                structure_images = random.sample(structure_images, per_class_count[each]) #per_class_count
                core = list(islice(cycle(core), len(structure_images)))
                for id, img in enumerate(structure_images):
                    structure1=self.load_image(img).cuda()
                    index+=1
                    counts[core[id]]+=1
                    pattern = os.path.join(minority_dataroot, str(each), f"*_{core[id]}_{each}.png")
                    style_images = glob.glob(pattern)

                    random_style_image=random.sample(style_images, 1)[0]
                    texture1=self.load_image(random_style_image).cuda()
                    structure_code, source_texture_code = model(structure1, command="encode")
                    target_structure_code, target_texture_code = model(texture1, command="encode")

                    output_image1 = model(structure_code.cuda(), target_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image1.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(op_dir,f"g_{index}_{core[id]}_{each}.png"))

                    output_image2 = model(structure_code.cuda(), source_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image2.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(recons_dir,f"g_str_{index}_{each}_{each}.png"))

                    output_image3 = model(target_structure_code.cuda(), target_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image3.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(recons_dir,f"g_txt_{index}_{core[id]}_{each}.png"))

                    
                all_counts.append(counts)
        print(all_counts)
        print("Done!")


            
    def evaluate_v_disease(self, model, bias_ratio, run_id):
        all_counts = []
        core= [0, 1]
        per_class_count = 4800 #6250 per subgroup
        op_dir = f"/home/all_model_generations/biaswap/generations_mimic/v_disease/{bias_ratio}/Run_{run_id}"
        recons_dir = f"/home/all_model_generations/biaswap/recons_mimic/v_disease/{bias_ratio}/Run_{run_id}"
        os.makedirs(op_dir, exist_ok=True)
        os.makedirs(recons_dir, exist_ok=True)
        resize_transform = transforms.CenterCrop(224)
        index=0
        with torch.no_grad():
            minority_dataroot = f"/home/all_data/mimic_biaswap_256/v_disease/{bias_ratio}/files/preproc_256x256/train/conflict"
            majority_dataroot = f"/home/all_data/mimic_biaswap_256/v_disease/{bias_ratio}/files/preproc_256x256/train/align"
            for each in core:
                counts = [0,0]
                spurious = core.copy()
                spurious.remove(each)
                print("========>",each)
                structure_images = glob.glob(os.path.join(majority_dataroot, str(each), f"*_{each}_{each}.png"))
                structure_images = random.sample(structure_images, per_class_count)
                spurious = list(islice(cycle(spurious), len(structure_images)))
                for id, img in enumerate(structure_images):
                    structure1=self.load_image(img).cuda()
                    index+=1
                    counts[spurious[id]]+=1
                    pattern = os.path.join(minority_dataroot, str(each), f"*_{each}_{spurious[id]}.png")
                    style_images = glob.glob(pattern)
                    random_style_image=random.sample(style_images, 1)[0]
                    texture1=self.load_image(random_style_image).cuda()
                    structure_code, source_texture_code = model(structure1, command="encode")
                    target_structure_code, target_texture_code = model(texture1, command="encode")

                    output_image1 = model(structure_code.cuda(), target_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image1.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(op_dir,f"g_{index}_{each}_{spurious[id]}.png"))

                    output_image2 = model(structure_code.cuda(), source_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image2.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(recons_dir,f"g_str_{index}_{each}_{each}.png"))

                    output_image3 = model(target_structure_code.cuda(), target_texture_code.cuda(), command="decode")
                    pil_image = transforms.ToPILImage()(torch.from_numpy(output_image3.squeeze(0).clamp(-1.0, 1.0).add(1.0).mul(0.5).cpu().numpy()))
                    resized_image = resize_transform(pil_image)
                    resized_image.save(os.path.join(recons_dir,f"g_txt_{index}_{each}_{spurious[id]}.png"))

                    
                all_counts.append(counts)
        print(all_counts)
        print("Done!")
            
