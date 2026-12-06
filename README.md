We provide the codes for the paper **Re-Examining the Impact of Observed Feature Correlations
on Minority Image Generation** in this repository. Following are the details for the ***Code Structure*** and ***Datasets*** used.

<br>

## Code Structure

### Conditional Deep Generative Models [With or Without Re-weighting]
<small>

| Model | Training |
|---|---|
| DCGAN | `./train_dcgan.py` |
| VAE | `./train_vae.py` |
| Diffusion Model | `./diffusion_model/Conditional-Diffusions/image_train.py` |

</small>
<br>

### Unconditional Deep Generative Models and Latent Optimization
<small>

| Model | Training |
|---|---|
| GAN | `./train_dcgan.py` |
| VAE | `./train_vae.py` |
| Diffusion Model | `./diffusion_latent_opt/mimic-cmnist-train-diffusion.py` |

</small>
<br>


### Image Translation DGMs
<small>

| Method | Code |
|---|---|
| BiaSwap | `./BiaSwap` |
| CycleGAN | [HazyResearch/model-patching CycleGAN](https://github.com/HazyResearch/model-patching/tree/master/augmentation/methods/cyclegan) |
| A^2 | [A2: Adaptive Augmentation for Effectively Mitigating Dataset Bias](https://github.com/anjaeju/A2-Adaptive-Augmentation-for-Effectively-Mitigating-Dataset-Bias) |

</small>
<br>


### Causal DGMs
<small>

| Model | Code |
|---|---|
| Causal-CHVAE | [biomedia-mira/causal-gen](https://github.com/biomedia-mira/causal-gen) |
| CausalGAN | [mkocaoglu/CausalGAN](https://github.com/mkocaoglu/CausalGAN) |

</small>
<br>


### Classifier and Oracle
<small>

| Task | Code |
|---|---|
| Training | `./train_cls.py` |
| Testing | `./test_cls.py` |
| DiME guidance classifiers for CelebA (DenseNet-121) | `./diffusion_latent_opt/train_densenet_celeba.py` |

</small>
<br>

### Sample Scripts for Training and Generation
<small>

| Model/Method | Training and Generation Scripts |
|---|---|
| Conditional and unconditional GAN, VAE | `./scripts/all_scripts.sh` |
| Latent optimization (GAN, VAE) | `./scripts/latent_opt` |
| Unconditional Diffusion Model and DiME | `./diffusion_latent_opt/scripts` |
| Conditional Diffusion Model | `./diffusion_model/Conditional-Diffusions/scripts` |
| Image Translation (BiaSwap) | `./BiaSwap/scripts` |

</small>
<br>

### Metric Calcultion
<small>

| Object | File |
|---|---|
| Codes | `./metrics/post_generation_check` |
| Configs | `./metrics/configs` |
| Scripts | `./metrics/sample_scripts` |
| Oracle Checkpoints | [Google Drive Link](https://drive.google.com/file/d/1dZgZPp_Q5JIawZnSQLdmCkHB4V8Kym7v/view?usp=sharing) |

</small>
<br>

### Conda Environments
We have the conda environments in  `./conda_environments`.

<small>

| Model/Method | Conda Environment |
|---|---|
| Unconditional Diffusion Model | dime_environment.yml |
| Conditional Diffusion Model | cDM_environment.yml |
| Image Translation (BiaSwap) | DL38_environment.yml |
| Others | py310_environment.yml |

</small>

**Setup Conda Environment:** conda env create -f <environment_name>.yml
<br>
**Activate Conda Environment:** conda activate <environment_name>

<br>

## Datasets

We leverage four datasets (Colored-MNIST, Co-occurrence MNIST, MIMIC-CXR, CelebA) for our analysis. Dataset files are available in `./data` within this code repository.

1. Colored-MNIST
- Correlation Strengths 95%, 98%, 99%, and 99.5%: [here](https://drive.google.com/drive/folders/1JEOqxrhU_IhkdcRohdbuEtFETUxfNmNT). This is obtained from https://github.com/kakaoenterprise/Learning-Debiased-Disentangled.
- Balanced Version and Metric Calculation Dataset: [here](https://drive.google.com/file/d/1EuteZVpD6WyF2uvo4TDH67Y9a5KyZKMt/view?usp=sharing)

2. Co-occurrence MNIST
- All correlation strengths: https://github.com/ruby-stha/CooccurrenceMNIST

3. MIMIC-CXR
- Reference: https://physionet.org/content/mimic-cxr/2.1.0/ (Further citations in the paper)
- The policies of the MIMIC-CXR dataset prevents us from reuploading it. However, we have referenced the source of the MIMIC-CXR dataset from which the readers can easily access it after filling out the access form.

4. CelebA
- Reference: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html 
- We use the aligned images with the official train, validation and test partition, and keep only faces with blond or black hair. The two attributes are gender and hair color.
- The versions are built by the data loaders, so only the original files are needed: a folder `img_align_celeba/` with the images, `list_eval_partition.csv` (columns `image_id`, `partition`) and `list_attr_celeba.csv` (the attribute list as CSV, first column `File_name`). The training and generation scripts take the folder that contains `img_align_celeba/` as the data directory.
