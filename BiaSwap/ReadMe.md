The code for BiaSwap is not publicly available. Thus, we referred to the code of [Swapping Autoencoder](https://github.com/taesungp/swapping-autoencoder-pytorch), the generative model that BiaSwap is based on, and edited it with BiaSwap-related operations as briefed in its [paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Kim_BiaSwap_Removing_Dataset_Bias_With_Bias-Tailored_Swapping_Augmentation_ICCV_2021_paper.pdf). 

### Arranging data for MIMIC training and generation

We first execute code in <b>BiaSwap/training_data_creation</b> in order to collect the data for training and generation for MIMIC.

### Scripts to Run
BiaSwap/scripts

### **Important!**
This repository adapts code from Adobe's Swapping Autoencoder project. That code is provided under the Adobe Research License and is restricted to noncommercial research purposes only. See `third_party/swapping-autoencoder-pytorch/LICENSE.txt` for details.