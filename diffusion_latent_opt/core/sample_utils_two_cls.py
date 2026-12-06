import os
import itertools
import numpy as np

from PIL import Image
from tqdm import tqdm
from scipy import linalg
from os import path as osp

import torch
import torch.nn as nn

from torch.nn import functional as F
from torchvision.datasets import ImageFolder
from torchvision.models import vgg19

from .gaussian_diffusion import _extract_into_tensor


# =======================================================
# Functions
# =======================================================


def load_from_DDP_model(state_dict):

    new_state_dict = {}
    for k, v in state_dict.items():
        if k[:7] == 'module.':
            k = k[7:]
        new_state_dict[k] = v
    return new_state_dict


# =======================================================
# Gradient Extraction Functions
# =======================================================


@torch.enable_grad()
def clean_class_cond_fn(x_t, y, classifier,
                        s, use_logits):
    '''
    Computes the classifier gradients for the guidance

    :param x_t: clean instance
    :param y: target
    :param classifier: classification model
    :param s: scaling classifier gradients parameter
    :param use_logits: compute the loss over the logits
    '''
    
    x_in = x_t.detach().requires_grad_(True)
    logits = classifier(x_in)

    y = y.to(logits.device).float()
    # Select the target logits,
    # for those of target 1, we take the logits as they are (sigmoid(logits) = p(y=1 | x))
    # for those of target 0, we take the negative of the logits (sigmoid(-logits) = p(y=0 | x))
    selected = y * logits - (1 - y) * logits
    if use_logits:
        selected = -selected
    else:
        selected = -F.logsigmoid(selected)

    selected = selected * s
    grads = torch.autograd.grad(selected.sum(), x_in)[0]

    return grads, selected.sum()



@torch.enable_grad()
def clean_multiclass_cond_fn(x_t, y, classifier_feature_extractor, classifier,
                             s, use_logits, use_CELoss):
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    x_in = x_t.detach().requires_grad_(True)
    if x_in.shape[1]==1: #1-channel
        x_repeat = x_in.repeat(1, 3, 1, 1)
        selected = classifier(classifier_feature_extractor(x_repeat)[2])
    else: #rgb
        selected = classifier(classifier_feature_extractor(x_in)[2])

    if use_CELoss:
        selected = criterion(selected, y)
    else:
        if not use_logits:
            selected = F.log_softmax(selected, dim=1)
        else:
            selected = -selected[range(len(y)), y]
    selected = selected * s
    grads = torch.autograd.grad(selected.sum(), x_in)[0]

    return grads, selected.sum()


@torch.enable_grad()
def clean_softmax_cond_fn(x_t, y, classifier, s):
    '''
    Classifier gradients for a single network with one softmax output per class (the CelebA DenseNets),
    with the cross-entropy towards y as in clean_multiclass_cond_fn with use_CELoss

    :param x_t: clean instance
    :param y: target class indices
    :param classifier: classification model returning class logits
    :param s: scaling classifier gradients parameter
    '''
    x_in = x_t.detach().requires_grad_(True)
    selected = F.cross_entropy(classifier(x_in), y.to(x_in.device).long(), reduction='none') * s
    grads = torch.autograd.grad(selected.sum(), x_in)[0]

    return grads, selected.sum()


@torch.enable_grad()
def dist_cond_fn(x_tau, z_t, x_t, alpha_t,
                 l1_loss, l2_loss,
                 l_perc):

    '''
    Computes the distance loss between x_t, z_t and x_tau
    :x_tau: initial image
    :z_t: current noisy instance
    :x_t: current clean instance
    :alpha_t: time dependant constant
    '''

    z_in = z_t.detach().requires_grad_(True)
    x_in = x_t.detach().requires_grad_(True)

    m1 = l1_loss * torch.norm(z_in - x_tau, p=1, dim=1).sum() if l1_loss != 0 else 0
    m2 = l2_loss * torch.norm(z_in - x_tau, p=2, dim=1).sum() if l2_loss != 0 else 0
    mv = l_perc(x_in, x_tau) if l_perc is not None else 0
    
    if isinstance(m1 + m2 + mv, int):
        return 0

    if isinstance(m1 + m2, int):
        grads = 0
    else:
        grads = torch.autograd.grad(m1 + m2, z_in)[0]

    if isinstance(mv, int):
        return grads
    else:
        return grads + torch.autograd.grad(mv, x_in)[0] / alpha_t


# =======================================================
# Sampling Function
# =======================================================


def get_DiME_iterative_sampling(use_sampling=False):
    '''
    Returns DiME's main algorithm to construct counterfactuals.
    The returned function computes x_t in a recursive way.
    Easy way to set the optional parameters into the sampling
    function such as the use_sampling flag.

    :param use_sampling: use mu + sigma * N(0,1) when computing
     the next iteration when estimating x_t
    '''
    @torch.no_grad()
    def p_sample_loop(diffusion,
                      model,
                      shape,
                      num_timesteps,
                      img,
                      t,
                      z_t=None,
                      clip_denoised=True,
                      model_kwargs=None,
                      device=None,
                      class_grad_fn=None,
                      class_grad_kwargs1=None,
                      class_grad_kwargs2=None,
                      dist_grad_fn=None,
                      dist_grad_kargs=None,
                      x_t_sampling=True,
                      is_x_t_sampling=False,
                      guided_iterations=9999999,
                      min_sqrt_alpha=0.0):

        '''
        :param :
        :param diffusion: diffusion algorithm
        :param model: DDPM model
        :param num_timesteps: tau, or the depth of the noise chain
        :param img: instance to be explained
        :param t: time variable
        :param z_t: noisy instance. If z_t is instantiated then the model
                    will denoise z_t
        :param clip_denoised: clip the noised data to [-1, 1]
        :param model_kwargs: useful when the model is conditioned
        :param device: torch device
        :param class_grad_fn: class function to compute the gradients of the classifier
                              has at least an input, x_t.
        :param class_grad_kwargs: Additional arguments for class_grad_fn
        :param dist_grad_fn: Similar as class_grad_fn, uses z_t, x_t, x_tau, and alpha_t as inputs
        :param dist_grad_kwargs: Additional args fot dist_grad_fn
        :param x_t_sampling: use sampling when computing x_t
        :param is_x_t_sampling: useful flag to distinguish when x_t is been generated
        :param guided_iterations: Early stop the guided iterations
        :param min_sqrt_alpha: skip guidance on steps with sqrt(alpha_bar_t) below this. The gradients are divided by
                               sqrt(alpha_bar_t), which the cosine schedule makes ~1e-4 at the first step
                               (0 keeps every step guided)
        '''

        x_t = img.clone()
        z_t = diffusion.q_sample(img, t) if z_t is None else z_t

        x_t_steps = []
        z_t_steps = []
        indices = list(range(num_timesteps))[::-1]

        for jdx, i in enumerate(indices):

            t = torch.tensor([i] * shape[0], device=device)
            x_t_steps.append(x_t.detach())
            z_t_steps.append(z_t.detach())

            # out is a dictionary with the following (self-explanatory) keys:
            # 'mean', 'variance', 'log_variance'
            out = diffusion.p_mean_variance(
                model,
                z_t,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=None,
                model_kwargs=model_kwargs,
            )

            # extract sqrtalphacum
            alpha_t = _extract_into_tensor(diffusion.sqrt_alphas_cumprod,
                                       t, shape)

            nonzero_mask = (
                (t != 0).float().view(-1, *([1] * (len(shape) - 1)))
            )  # no noise when t == 0

            grads = 0
            all_cls_loss = 0
            guide = guided_iterations > jdx and alpha_t.min().item() >= min_sqrt_alpha

            if (class_grad_fn is not None) and guide:
                cls_grad1, cls_loss1 = class_grad_fn(x_t=x_t,
                                              **class_grad_kwargs1)
                cls_grad1 = cls_grad1 / alpha_t
                grads = grads + cls_grad1
                print("Classifier1 grad: ", cls_grad1.mean())
                cls_grad2, cls_loss2 = class_grad_fn(x_t=x_t,
                                              **class_grad_kwargs2)
                cls_grad2 = cls_grad2 / alpha_t
                grads = grads + cls_grad2
                print("Classifier2 grad: ", cls_grad2.mean())

            if (dist_grad_fn is not None) and guide:
                grads = grads + dist_grad_fn(z_t=z_t,
                                             x_tau=img,
                                             x_t=x_t,
                                             alpha_t=alpha_t,
                                             **dist_grad_kargs)

            if (class_grad_fn is not None) and guide:
                print("Gradient: ", grads.mean())
                all_cls_loss = cls_loss1+cls_loss2
                print("All Cls loss: ", all_cls_loss.mean())

            out["mean"] = (
                out["mean"].float() -
                out["variance"] * grads
            )

            if not x_t_sampling:
                z_t = out["mean"]

            else:
                z_t = (
                    out["mean"] +
                    nonzero_mask * torch.exp(0.5 * out["log_variance"]) * torch.randn_like(img)
                )

            # x_t is only read by the guidance, so it is estimated only when the next step is guided
            next_guided = (i > 0 and guided_iterations > jdx + 1 and
                           _extract_into_tensor(diffusion.sqrt_alphas_cumprod, t - 1, shape).min().item() >= min_sqrt_alpha)

            # produce x_t in a brute force manner
            if (num_timesteps - (jdx + 1) > 0) and (class_grad_fn is not None) and (dist_grad_fn is not None) and next_guided:
                x_t = p_sample_loop(
                    diffusion=diffusion,
                    model=model,
                    model_kwargs=model_kwargs,
                    shape=shape,
                    num_timesteps=num_timesteps - (jdx + 1),
                    img=img,
                    t=None,
                    z_t=z_t,
                    clip_denoised=True,
                    device=device,
                    x_t_sampling=use_sampling,
                    is_x_t_sampling=True,
                )[0]

        return z_t, x_t_steps, z_t_steps, all_cls_loss

    return p_sample_loop


# =======================================================
# Classes
# =======================================================


class ChunkedDataset:
    def __init__(self, dataset, chunk=0, num_chunks=1):
        self.dataset = dataset
        self.indexes = [i for i in range(len(dataset)) if (i % num_chunks) == chunk]

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, idx):
        i = [self.indexes[idx]]
        i += list(self.dataset[i[0]])
        return i


class ImageSaver():
    def __init__(self, output_path, exp_name, extention='.png', cf_type=None):
        self.output_path = output_path
        self.exp_name = exp_name
        self.idx = 0
        self.extention = extention
        self.cf_type = cf_type
        self.construct_directory()

    def construct_directory(self):

        if self.cf_type == 'random_z':
            os.makedirs(osp.join(self.output_path, 'Original'), exist_ok=True)
            os.makedirs(osp.join(self.output_path, 'Results', self.exp_name, 'CF'), exist_ok=True)
        else:
            os.makedirs(osp.join(self.output_path, 'Original', "majority"), exist_ok=True)
            os.makedirs(osp.join(self.output_path, 'Original', "minority"), exist_ok=True)
            os.makedirs(osp.join(self.output_path, 'Results', self.exp_name, 'CF', "majority"), exist_ok=True)
            os.makedirs(osp.join(self.output_path, 'Results', self.exp_name, 'CF', "minority"), exist_ok=True)

    def __call__(self, imgs, cfs, target_lbl1, target_lbl2, indexes=None, source_paths=None, generate_for=None):

        for idx in range(len(imgs)):
            current_idx = indexes[idx] if indexes is not None else idx + self.idx
            self.save_img(img=imgs[idx],
                          cf=cfs[idx],
                          idx=current_idx,
                          target_lbl1=target_lbl1[idx].item(),
                          target_lbl2=target_lbl2[idx].item(),
                          source_path=source_paths if source_paths is None else source_paths[idx],
                          generate_for=generate_for)

        self.idx += len(imgs)

    @staticmethod
    def select_folder():
        return ''

    @staticmethod
    def preprocess(img):
        '''
        remove last dimension if it is 1
        '''
        if img.shape[2] > 1:
            return img
        else:
            return np.squeeze(img, 2)

    def save_img(self, img, cf, idx, target_lbl1, target_lbl2, source_path, generate_for):
        output_path = osp.join(self.output_path, 'Results',
                               self.exp_name)
        img_name = f'{idx}'.zfill(7)
        if generate_for is None: #indicating the case for cf_type = random_z
            orig_path = osp.join(self.output_path, 'Original', img_name + self.extention)
        else:
            orig_path = osp.join(self.output_path, 'Original', generate_for, img_name + self.extention)

        img = Image.fromarray(self.preprocess(img))
        img.save(orig_path)

        cf = Image.fromarray(self.preprocess(cf))
        if generate_for is None: #indicating the case for cf_type = random_z
            cf.save(osp.join(output_path, 'CF', img_name + "_" + str(target_lbl1)+ "_"+ str(target_lbl2) +self.extention))
        else:
            source_path=source_path.split("/")[-1].split(".")[0]
            cf.save(osp.join(output_path, 'CF', generate_for, img_name + "_" + str(source_path) + "_"+ str(target_lbl1)+ "_"+ str(target_lbl2) +self.extention))


class Normalizer(nn.Module):
    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
        self.register_buffer('sigma', torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))

    def forward(self, x):
        x = (torch.clamp(x, -1, 1) + 1) / 2
        x = (x - self.mu) / self.sigma
        return self.classifier(x)


class SingleLabel(ImageFolder):
    def __init__(self, query_label, **kwargs):
        super().__init__(**kwargs)
        self.query_label = query_label

        # remove those instances that do no have the
        # query label

        old_len = len(self)
        instances = [self.targets[i] == query_label
                     for i in range(old_len)]
        self.samples = [self.samples[i]
                        for i in range(old_len) if instances[i]]
        self.targets = [self.targets[i]
                        for i in range(old_len) if instances[i]]
        self.imgs = [self.imgs[i]
                     for i in range(old_len) if instances[i]]


class SlowSingleLabel():
    def __init__(self, query_label, dataset, maxlen=float('inf')):
        self.dataset = dataset
        self.indexes = []
        if isinstance(dataset, ImageFolder):
            self.indexes = np.where(np.array(dataset.targets) == query_label)[0]
            self.indexes = self.indexes[:maxlen]
        else:
            print('Slow route. This may take some time!')
            if query_label != -1:
                for idx, (_, l) in enumerate(tqdm(dataset)):

                    l = l['y'] if isinstance(l, dict) else l
                    if l == query_label:
                        self.indexes.append(idx)

                    if len(self.indexes) == maxlen:
                        break
            else:
                self.indexes = list(range(min(maxlen, len(dataset))))

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, idx):
        return self.dataset[self.indexes[idx]]


class PerceptualLoss(nn.Module):
    def __init__(self, layer, c):
        super().__init__()
        self.c = c
        vgg19_model = vgg19(pretrained=True)
        vgg19_model = nn.Sequential(*list(vgg19_model.features.children())[:layer])
        self.model = Normalizer(vgg19_model)
        self.model.eval()

    def forward(self, x0, x1):
        B = x0.size(0)

        l = F.mse_loss(self.model(x0).view(B, -1), self.model(x1).view(B, -1),
                       reduction='none').mean(dim=1)
        return self.c * l.sum()


class extra_data_saver():
    def __init__(self, output_path, exp_name):
        self.idx = 0
        self.exp_name = exp_name

    def __call__(self, x_ts, indexes=None):
        n_images = x_ts[0].size(0)
        n_steps = len(x_ts)

        for i in range(n_images):
            current_idx = indexes[i] if indexes is not None else i + self.idx
            os.makedirs(osp.join(self.output_path, self.exp_name, str(current_idx).zfill(6)), exist_ok=True)

            for j in range(n_steps):
                cf = x_ts[j][i, ...]

                # renormalize the image
                cf = ((cf + 1) * 127.5).clamp(0, 255).to(torch.uint8)
                cf = cf.permute(1, 2, 0)
                cf = cf.contiguous().cpu().numpy()
                cf = Image.fromarray(cf)
                cf.save(osp.join(self.output_path, self.exp_name, str(current_idx).zfill(6), str(j).zfill(4) + '.png'))

        self.idx += n_images


class X_T_Saver(extra_data_saver):
    def __init__(self, output_path, exp_path, extention='.png'):
        super().__init__(output_path, exp_path)
        self.output_path = osp.join(output_path, 'x_t')


class Z_T_Saver(extra_data_saver):
    def __init__(self, output_path, exp_path, extention='.png'):
        super().__init__(output_path, exp_path)
        self.output_path = osp.join(output_path, 'z_t')


class Mask_Saver(extra_data_saver):
    def __init__(self, output_path, exp_path, extention='.png'):
        super().__init__(output_path, exp_path)
        self.output_path = osp.join(output_path, 'masks')

    def __call__(self, masks, indexes=None):
        '''
        Masks are non-binarized 
        '''
        n_images = masks[0].size(0)
        n_steps = len(masks)

        for i in range(n_images):
            current_idx = indexes[i] if indexes is not None else i + self.idx
            os.makedirs(osp.join(self.output_path, self.exp_name, str(current_idx).zfill(6)), exist_ok=True)

            for j in range(n_steps):
                cf = masks[j][i, ...]
                cf = torch.cat((cf, (cf > 0.5).to(cf.dtype)), dim=-1)

                # renormalize the image
                cf = (cf * 255).clamp(0, 255).to(torch.uint8)
                cf = cf.permute(1, 2, 0)
                cf = cf.squeeze(dim=-1)
                cf = cf.contiguous().cpu().numpy()
                cf = Image.fromarray(cf)
                cf.save(osp.join(self.output_path, self.exp_name, str(current_idx).zfill(6), str(j).zfill(4) + self.extention))

        self.idx += n_images
