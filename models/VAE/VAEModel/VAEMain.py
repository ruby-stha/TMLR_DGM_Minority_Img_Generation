import sys
sys.path.append("..")
from .types_ import *
from torch.nn import functional as F
from .VAEEncode import VAEEncode
from .VAEDecode import VAEDecode


class VAEMain(nn.Module):
    """
    This is the main VAE file. The VAE variant that is used is Beta-VAE.
    """
    def __init__(self,
                 data_channels: int,
                 img_hw: int,
                 latent_dim: int,
                 final_encoder_size: int,
                 model_type: str = "custom",
                 use_labels = False,
                 n_labels = 0,
                 kernel_size = 7,
                 img_size = None,
                 **kwargs):
        super(VAEMain, self).__init__()
        self.latent_dim = latent_dim
        n_channels = [32, 64, 128, 256, 512, 1024]
        self.data_channels = data_channels
        if use_labels:
            self.encoder = VAEEncode(data_channels + n_labels, img_hw, latent_dim, final_encoder_size, n_channels, model_type, kernel_size, img_size)
            self.decoder = VAEDecode(latent_dim + n_labels, data_channels, img_hw, final_encoder_size, n_channels, model_type, img_size)
        else:
            self.encoder = VAEEncode(data_channels, img_hw, latent_dim, final_encoder_size, n_channels, model_type, kernel_size, img_size)
            self.decoder = VAEDecode(latent_dim, data_channels, img_hw, final_encoder_size, n_channels, model_type, img_size)
        self.model_type = model_type
        self.use_labels = use_labels


    # This method performs reparameterization using the mean and variance produced by the encoder.
    def reparameterization_trick(self, mu: Tensor, log_var: Tensor) -> Tensor:
        std = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def get_z(self, inp: Tensor):
        mu, log_var = self.encoder(inp)
        z = self.reparameterization_trick(mu, log_var)
        return z

    # This method performs three important VAE steps: encoding, reparameterization, and decoding.
    def forward(self, inp: Tensor, labels = None) -> List[Tensor]:
        mu, log_var = self.encoder(inp)
        z = self.reparameterization_trick(mu, log_var)
        if self.use_labels:
            z = torch.cat ((z, labels), dim = 1)
        return [self.decoder(z), inp[:,:self.data_channels,:,:], mu, log_var]
            

    """
    This method computes the loss function of VAE. It includes two main losses:
    - Reconstruction Loss: The mean square error between the raw data and the decoded data.
    - KL Divergence: It indicates how different our latent distribution is from standard gaussian distribution N(0,1).
    """
    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        reconstructed_data = args[0]
        inp = args[1]
        
        assert (reconstructed_data.shape[1] == inp.shape[1])
        
        mu = args[2]
        log_var = args[3]
        beta = kwargs['beta']
        reconstruction_loss = torch.mean(torch.mean(F.mse_loss(reconstructed_data, inp, reduction="none"),
                                                   dim=(1, 2, 3)))
        kld_loss = torch.mean(-0.5 * torch.mean(1 + log_var - mu ** 2 - log_var.exp(), dim=1), dim=0)
        kld_loss = kld_loss * beta
        loss = reconstruction_loss + kld_loss
        return {'loss': loss, 'Reconstruction_Loss': reconstruction_loss.detach(), 'KLD': kld_loss.detach()}

    # This method takes as input any raw data tensor and returns the VAE decoded data.
    def generate(self, x: Tensor, labels = None) -> Tensor:
        if self.use_labels:
            return self(x, labels)[0]
        else:
            return self(x)[0]

    # This method simply returns the count of latent dimensions.
    def get_latent_dim(self):
        return self.latent_dim
