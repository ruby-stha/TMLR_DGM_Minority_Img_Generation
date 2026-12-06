# Re-Examining the Impact of Observed Feature Correlations on Minority Image Generation
[![TMLR 2026](https://img.shields.io/badge/TMLR-2026-blue.svg)](https://openreview.net/forum?id=0xAz4cvIiY)
[![OpenReview](https://img.shields.io/badge/OpenReview-hJr9cnGL1d-8c1b13.svg)](https://openreview.net/forum?id=0xAz4cvIiY)

Official repository for the **TMLR 2026** paper: **Re-Examining the Impact of Observed Feature Correlations on Minority Image Generation**  

---
## Overview

Feature correlations in observed data lead to underrepresented minority samples whose feature combinations do not align with the majority. Deep generative models (DGMs) are increasingly used to synthesize these underrepresented images, *e.g.,* for explaining whether a classifier has inherited feature correlations, augmenting and balancing training data with such correlations, or representing specific interventional/counterfactual samples when observed correlation can be explained by causation. Despite this increasing use, there is currently a critical knowledge gap: *what is the impact of feature correlation on DGM’s ability to generate minority images, and to what extent can existing models mitigate this impact?* This paper is poised to reconcile this knowledge gap with a comprehensive evaluation framework spanning a broad range of modeling strategies, generation settings, metrics, and data, providing empirical evidence for unresolved gaps in minority image generation and potential directions towards solutions. With these, we advocate the need to prioritize systematic approaches to address the central challenge of feature correlation when training DGMs to synthesize images underrepresented in the observed data.

---

## Code Structure

#### Conditional Deep Generative Models [With or Without Re-weighting]
<small>

| Model | Training |
|---|---|
| DCGAN | `./train_dcgan.py` |
| VAE | `./train_vae.py` |
| Diffusion Model | `./diffusion_model/Conditional-Diffusions/image_train.py` |

</small>

#### Unconditional Deep Generative Models
<small>

| Model | Training |
|---|---|
| GAN | `./train_dcgan.py` |
| VAE | `./train_vae.py` |
| Diffusion Model | `./diffusion_latent_opt/train_diffusion.py` |

</small>


#### Image Translation DGMs
<small>

| Method | Code |
|---|---|
| BiaSwap | `./BiaSwap` |
| CycleGAN | [HazyResearch/model-patching CycleGAN](https://github.com/HazyResearch/model-patching/tree/master/augmentation/methods/cyclegan) |
| A^2 | [A2: Adaptive Augmentation for Effectively Mitigating Dataset Bias](https://github.com/anjaeju/A2-Adaptive-Augmentation-for-Effectively-Mitigating-Dataset-Bias) |

</small>


#### Causal DGMs
<small>

| Model | Code |
|---|---|
| Causal-CHVAE | [biomedia-mira/causal-gen](https://github.com/biomedia-mira/causal-gen) |
| CausalGAN | [mkocaoglu/CausalGAN](https://github.com/mkocaoglu/CausalGAN) |

</small>


#### Classifier and Oracle
<small>

| Task | Code |
|---|---|
| Training | `./train_cls.py` |
| Testing | `./test_cls.py` |
| DiME guidance classifiers for CelebA (DenseNet-121) | `./diffusion_latent_opt/train_densenet_celeba.py` |

</small>


#### Sample Scripts for Training and Generation
<small>

| Model/Method | Training and Generation Scripts |
|---|---|
| Conditional and unconditional GAN, VAE | `./scripts/all_scripts.sh` |
| Latent optimization (GAN, VAE) | `./scripts/latent_opt` |
| Unconditional Diffusion Model and DiME | `./diffusion_latent_opt/scripts` |
| Conditional Diffusion Model | `./diffusion_model/Conditional-Diffusions/scripts` |
| Image Translation (BiaSwap) | `./BiaSwap/scripts` |

</small>


#### Metric Calculation
<small>

| Object | File |
|---|---|
| Codes | `./metrics/post_generation_check` |
| Configs | `./metrics/configs` |
| Scripts | `./metrics/sample_scripts` |
| Oracle Checkpoints | [Google Drive Link](https://drive.google.com/file/d/1dZgZPp_Q5JIawZnSQLdmCkHB4V8Kym7v/view?usp=sharing) |

</small>


#### Conda Environments
We have the conda environments in `./conda_environments`.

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

---

## Datasets

We leverage four datasets (Colored-MNIST, Co-occurrence MNIST, MIMIC-CXR, CelebA) for our analysis. The data loaders are in `./data`.

1. Colored-MNIST
- Correlation strengths 95%, 98%, 99%, and 99.5%: [here](https://drive.google.com/drive/folders/1JEOqxrhU_IhkdcRohdbuEtFETUxfNmNT). This is obtained from https://github.com/kakaoenterprise/Learning-Debiased-Disentangled.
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
