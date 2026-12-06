from .types_ import *

class VAEDecode(nn.Module):
    """
    This file performs the decoding process of the Variational AutoEncoder.
    """
    def __init__(self,
                 latent_dim=50,
                 img_channels=3,
                 img_hw=32, 
                 final_encoder_size=1,
                 n_channels=[32, 64, 128, 256, 512, 1024],
                 model_type="custom",
                 img_size=None):
        super(VAEDecode, self).__init__()
        self.model_type = model_type
        self.img_channels = img_channels
        self.img_hw = img_hw
        if model_type == "custom":
            self.final_encoder_size = final_encoder_size
            layers = []
            if img_size is None:
                self.start_hw = (final_encoder_size, final_encoder_size)
                n_start = final_encoder_size
                final_stride = 2
            else:
                # non-square images like cooccurrence mnist: start from img_size / 32 and keep the last stage at stride 1
                scale = 2 ** (len(n_channels) - 1)
                h, w = img_size
                if h % scale or w % scale:
                    raise ValueError(f"img_size {img_size} must be divisible by {scale}")
                self.start_hw = (h // scale, w // scale)
                n_start = self.start_hw[0] * self.start_hw[1]
                final_stride = 1
            self.decoder_input = nn.Linear(latent_dim, n_channels[-1] * n_start)
            n_channels.reverse()
            for i in range(len(n_channels) - 1):
                layers.append(
                    nn.Sequential(
                        nn.ConvTranspose2d(in_channels=n_channels[i],
                                        out_channels=n_channels[i + 1],
                                        kernel_size=3,
                                        stride=2,
                                        padding=1,
                                        output_padding=1),
                        nn.BatchNorm2d(n_channels[i + 1]),
                        nn.ReLU())
                )

            layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(n_channels[-1],
                                    n_channels[-1],
                                    kernel_size=3,
                                    stride=final_stride,
                                    padding=1,
                                    output_padding=final_stride - 1),
                    nn.BatchNorm2d(n_channels[-1]),
                    nn.ReLU(),
                    nn.Conv2d(in_channels=n_channels[-1], out_channels=img_channels, kernel_size=3, padding=1),
                    nn.Tanh()
                ))
            self.decoder = nn.Sequential(*layers)
        elif model_type == "mlp-simple":
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 100),
                nn.ReLU(),
                nn.Linear(100, 100),
                nn.ReLU(),
                nn.Linear(100, img_channels*img_hw*img_hw),
                nn.Tanh()  
            )
        elif model_type == "mlp-complex":
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.Linear(512, 1024),
                nn.ReLU(),
                nn.Linear(1024, img_channels*img_hw*img_hw),
                nn.Tanh()  
            )


    def forward(self, z: Tensor):
        """
        Input z: The encoded data after application of reparameterization trick.
        Executes the decoder neural network and returns the final decoded output.
        """
        decoder_op = None
        if self.model_type == "custom":
            decoder_in = self.decoder_input(z)
            decoder_in = decoder_in.view(-1, 1024, *self.start_hw)
            decoder_op = self.decoder(decoder_in)
        elif self.model_type == "mlp-simple" or self.model_type == "mlp-complex":
            decoder_op = self.decoder(z)
            decoder_op = decoder_op.reshape(len(z), self.img_channels, self.img_hw, self.img_hw)
        return decoder_op

