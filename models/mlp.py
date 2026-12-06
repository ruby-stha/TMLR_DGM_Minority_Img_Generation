import torch.nn as nn
import torch

class MLP(nn.Module):
    def __init__(self, latent_dim, num_classes = 10, noise_std = 0.1):
        super(MLP, self).__init__()
        self.classifier = nn.Linear(latent_dim, num_classes)
        self.noise_std = noise_std
        
    def forward(self, z, use_relu = True, add_noise=True):
        
        if add_noise:
            noise = torch.randn_like(z) * self.noise_std
            z = z + noise
        
        if use_relu:
            z = nn.functional.relu(z)
        return self.classifier(z)