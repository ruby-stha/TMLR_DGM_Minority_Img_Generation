from .types_ import *
import torchvision
from models.resnet import ResNet18

class VAEEncode(nn.Module):
    """
    This file performs the encoding process of the Variational AutoEncoder and is also used as 
    the representation layer of classifiers/oracle.
    """
    def __init__(self,
                 data_channels: int,
                 img_hw: int,
                 latent_dim: int,
                 final_encoder_size: int,
                 n_channels: List[int],
                 model_type: str = "custom",
                 kernel_size = 7,
                 img_size = None):
        super(VAEEncode, self).__init__()
        self.model_type = model_type
        padding = kernel_size // 2
        if model_type == "custom":
            layers = []
            for out in n_channels:
                layers.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels=data_channels, out_channels=out, kernel_size=kernel_size, stride=2, padding=padding),
                        nn.BatchNorm2d(out),
                        nn.ReLU(inplace=True))
                )
                data_channels = out
                
            self.encoder = nn.Sequential(*layers)
            self.final_encoder_size = final_encoder_size
            self.linear_mu = nn.Linear(n_channels[-1]*self.final_encoder_size, latent_dim)
            self.linear_var = nn.Linear(n_channels[-1]*self.final_encoder_size, latent_dim)
        elif model_type == "mlp-simple":
            self.encoder = nn.Sequential(
                nn.Linear(data_channels * img_hw * img_hw, 100),
                nn.ReLU(),
                nn.Linear(100, 100),
                nn.ReLU(),
                nn.Linear(100, latent_dim),
                nn.ReLU()
            )
            self.linear_mu = nn.Linear(latent_dim,latent_dim)
            self.linear_var = nn.Linear(latent_dim,latent_dim)
        elif model_type == "mlp-complex":
            self.encoder = nn.Sequential(
                nn.Linear(data_channels * img_hw * img_hw, 1024),
                nn.ReLU(),
                nn.Linear(1024, 512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, latent_dim),
                nn.ReLU()
            )
            self.linear_mu = nn.Linear(latent_dim,latent_dim)
            self.linear_var = nn.Linear(latent_dim,latent_dim)
        elif self.model_type == "efficientnet_b1":
            efficientnet = torchvision.models.efficientnet_b1(pretrained=False)
            self.encoder = nn.Sequential(*list(efficientnet.children())[:-1])  # discard last layer
            self.linear_mu = nn.Linear(efficientnet.classifier[1].in_features, latent_dim)
            self.linear_var = nn.Linear(efficientnet.classifier[1].in_features, latent_dim)
        elif model_type == "cnn-simple":
            h, w = img_size if img_size is not None else (img_hw, img_hw)
            self.encoder = nn.Sequential(
                nn.Conv2d(data_channels, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(64 * (h // 8) * (w // 8), latent_dim),
                nn.ReLU()
            )
            self.linear_mu = nn.Linear(latent_dim,latent_dim)
            self.linear_var = nn.Linear(latent_dim,latent_dim)
        elif self.model_type == "resnet18":
            self.resnet_model = ResNet18()


    def forward(self, inp):
        """
        Input inp: the raw data matrix.
        Performs encoding, flattens the output from the last CNN layer, and creates mu and variance vectors
        for each data in latent space.
        """
        if self.model_type == "custom":
            flattened = torch.flatten(self.encoder(inp), start_dim=1)
        elif self.model_type == "cnn-simple":
            flattened = self.encoder(inp)
        elif self.model_type == "mlp-simple" or self.model_type == "mlp-complex":
            inp = inp.reshape(len(inp), -1)
            flattened = self.encoder(inp)
        elif self.model_type == "efficientnet_b1":
            out = self.encoder(inp)
            flattened = torch.flatten(out, start_dim=1)
        elif self.model_type == "resnet18":
            encodings = self.resnet_model(inp)
            return encodings
        mu = self.linear_mu(flattened)
        log_var = self.linear_var(flattened)
        return [mu, log_var]
