import torch.nn as nn
import torch

class Generator(nn.Module):
    def __init__(self, hidden_dim = 100, out_channels = 3, img_size = (64, 64)) -> None:
        super(Generator, self).__init__()
        h, w = img_size
        if h % 8 or w % 8:
            raise ValueError(f"img_size {img_size} must be divisible by 8")
        self.start_hw = (h // 8, w // 8)
        self.fc1 = nn.Linear (hidden_dim, 512 * self.start_hw[0] * self.start_hw[1])
        
        self.main = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(512, 256, (4, 4), (2, 2), (1, 1), bias=True),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, (4, 4), (2, 2), (1, 1), bias=True),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, (4, 4), (2, 2), (1, 1), bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, out_channels, (3, 3), (1, 1), (1, 1), bias=True),
            nn.Tanh() 
        )

    def forward(self, x):
        x = self.fc1 (x)
        x =  x.view(-1, 512, *self.start_hw)
        x = self.main (x)
        return x


    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
                    
class Discriminator(nn.Module):
    def __init__(self, in_channels=3, img_size=(64, 64)) -> None:
        super(Discriminator, self).__init__()
        h, w = img_size
        if h % 8 or w % 8:
            raise ValueError(f"img_size {img_size} must be divisible by 8")
        # the 5x5 stride-4 head only fits the 8x8 map of a 64x64 input
        if (h, w) == (64, 64):
            head = nn.Conv2d(256, 1, (5, 5), (4, 4), (0, 0), bias=True)
        else:
            head = nn.Conv2d(256, 1, (h // 8, w // 8), (1, 1), (0, 0), bias=True)
        self.main = nn.Sequential(
            # Input is 3 x 64 x 64
            nn.Conv2d(in_channels, 64, (4, 4), (2, 2), (1, 1), bias=True),
            nn.LeakyReLU(0.2, True),
           
            nn.Conv2d(64, 128, (4, 4), (2, 2), (1, 1), bias=True),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
          
            nn.Conv2d(128, 256, (4, 4), (2, 2), (1, 1), bias=True),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),
            
            head,
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.main(x)
        out = torch.flatten(out, 1)
        return out


### CXR Model

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class CXRModel_Generator(nn.Module):
    def __init__(self, hidden_dim =100, kernel_size=5, out_channels=3):
        super(CXRModel_Generator, self).__init__()
        
        self.filters = [256, 128, 64, 32]
        self.kernel_size = kernel_size
        self.padding = 2  # Equivalent to 'same' padding in TensorFlow
        self.fc1 = nn.Linear(hidden_dim, 1024)
        self.fc2 = nn.Linear(1024, 8 * 8 * self.filters[0])
        
        # Layer Normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm([self.filters[0], 8, 8]),
            nn.LayerNorm([self.filters[1], 16, 16]),
            nn.LayerNorm([self.filters[2], 32, 32]),
            nn.LayerNorm([self.filters[3], 64, 64]),
        ])
        
        # Transposed Convolutional layers
        self.deconv_layers = nn.ModuleList([
            nn.ConvTranspose2d(self.filters[0], self.filters[1], kernel_size=self.kernel_size, padding=self.padding, output_padding=1, stride=2),
            nn.ConvTranspose2d(self.filters[1], self.filters[2], kernel_size=self.kernel_size, padding=self.padding, output_padding=1, stride=2),
            nn.ConvTranspose2d(self.filters[2], self.filters[3], kernel_size=self.kernel_size, padding=self.padding, output_padding=1, stride=2),
            nn.ConvTranspose2d(self.filters[3], out_channels, kernel_size=self.kernel_size, padding=self.padding),
        ])
        
    def forward(self, inputs):
        
        x = F.relu(self.fc1(inputs))
        x = F.relu(self.fc2(x))
        
        x = x.view(-1, self.filters[0], 8, 8)  # Reshape for ConvTranspose2d
        
        for i, (conv, norm) in enumerate(zip(self.deconv_layers, self.layer_norms)):
            x = norm(x)
            x = F.relu(x)
            x = conv(x)
        
        x = torch.sigmoid(x)
        
        return x


class CXRModel_Discriminator(nn.Module):
    def __init__(self, kernel_size = 5, in_channels=3):
        super(CXRModel_Discriminator, self).__init__()
        
        self.filters = [32, 64, 128, 256]
        self.kernel_size = kernel_size
        self.padding = 1  # Equivalent to 'same' padding in TensorFlow
        
        self.conv_layers = nn.ModuleList()
        self.leaky_relus = nn.ModuleList()
        
        for filter in self.filters:
            strides = 2 if filter < 256 else 1
            self.conv_layers.append(nn.Conv2d(in_channels=in_channels if len(self.conv_layers) == 0 else self.filters[self.filters.index(filter)-1], 
                                              out_channels=filter, 
                                              kernel_size=self.kernel_size, 
                                              stride=strides, 
                                              padding=self.padding, 
                                              bias=True))
            self.leaky_relus.append(nn.LeakyReLU(negative_slope=0.2))
        
        self.flatten = nn.Flatten()
        
        self.fc2 = nn.Linear(self.filters[-1] * 5 * 5, 256)
        self.dropout = nn.Dropout(0.3)
        self.fc3 = nn.Linear(256, 1)
        
    def forward(self, x):
        for conv, leaky_relu in zip(self.conv_layers, self.leaky_relus):
            x = conv(x)
            x = leaky_relu(x)
        
        x_flat = self.flatten(x)
        
        
        labelsOutput = F.relu(self.fc2(x_flat))
        labelsOutput = self.dropout(labelsOutput)
        labelsOutput = self.fc3(labelsOutput)
        labelsOutput = F.sigmoid(labelsOutput)
        
        return labelsOutput