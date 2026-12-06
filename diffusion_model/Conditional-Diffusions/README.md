# Conditional Diffusion

Double Conditional Diffusion Model implementation based on OpenAI's [Improved Diffusion](https://github.com/openai/improved-diffusion) repository. Improved Diffusion is provided under the MIT License. See `third_party/improved-diffusion/LICENSE.txt` for details.

### Key Features

- Training Pipeline for Dual Label Conditioning
- Two Different types of training strategies, 
    1. Regular Training 
    2. Sample Overweighting
- Flexible Sampling Strategies across two types of generations (random and inferred), described in the current work

### Dataset Format
We first collect dataset at different ratios in different folders, following code similar to ./BiaSwap/training_data_creation.

Images for training should follow the naming convention: `img_<id>_<attribute1>_<attribute2>.png` (e.g., img_2395_0_1.png). The only two important items parsed are the last two attributes in filenames while building the data loader and condition signals. 

### Training

To train a diffusion model, run the training script for your specific dataset:

```bash
./scripts/train_{dataset_type}.sh
```

**Available Dataset Types:**
- `mimic` - For MIMIC dataset training
- `cmnist` - For Colored-MNIST dataset training

Each training script contains sample hyperparameters for the respective dataset.

**Training Configuration:**
- Use `--oversample True` to enable weighted oversampling for imbalanced samples
- Edit the respective training script to modify other parameters if needed
- Adjust batch size, learning rate, and epochs as needed, default values set are what was used for running experiments for the current work. 

### Generation/Sampling

1. Sample script to generate samples from a trained model:

```bash
./scripts/sample.sh
```

2. Sample script to generate inferred / counterfactual samples from a trained model:

```bash
./scripts/infer_sample.sh
```

**Sampling Options:**
- Modify `./scripts/sample.sh` to adjust sampling parameters for the diffusion model
- Specify log directory for generated samples
- Specify root folder of factual samples for Counterfactual Generations.

