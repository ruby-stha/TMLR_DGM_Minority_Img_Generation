'''
DenseNet-121 classifiers that guide the unconditional diffusion model on CelebA.
Adapted from https://github.com/ServiceNow/beyond-trivial-explanations
'''

import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import DenseNet121_Weights

# Label each task predicts, in the order of CelebA's y = [Hair_Color, Female]. The two classes are the label values
# (Hair_Color: 0 black, 1 blond; Female: 0 male, 1 female).
CELEBA_LABELS = ("Hair_Color", "Female")
TASK_LABEL = {"hair": "Hair_Color", "gender": "Female"}


def make_activation(activation: str, softplus_beta: float) -> torch.nn.Module:
    if activation == "relu":
        return torch.nn.ReLU()
    if activation == "softplus":
        return torch.nn.Softplus(beta=softplus_beta)
    raise ValueError(f"unknown activation {activation!r}")


class DenseNet121(torch.nn.Module):
    """torchvision DenseNet-121 features with every ReLU replaced by `activation` (relu keeps the original network).
    """

    def __init__(self, pretrained: bool = False, activation: str = "relu", softplus_beta: float = 10.0):
        super().__init__()
        self.feat_extract = torchvision.models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        self.feat_extract.classifier = torch.nn.Identity()
        for module in list(self.feat_extract.features.modules()):
            for name, child in module.named_children():
                if isinstance(child, torch.nn.ReLU):
                    setattr(module, name, make_activation(activation, softplus_beta))
        self.final_activation = make_activation(activation, softplus_beta)
        self.output_size = 1024

    def forward(self, x):
        out = self.final_activation(self.feat_extract.features(x))
        return torch.flatten(F.adaptive_avg_pool2d(out, (1, 1)), 1)


class ClassificationModel(torch.nn.Module):
    """DenseNet-121 softmax classifier of one CelebA label, task "hair" or "gender".
    """

    def __init__(self, task: str = "gender", pretrained: bool = True, path_to_weights: str | None = None,
                 input_size: int | None = None, activation: str = "relu", softplus_beta: float = 10.0):
        super().__init__()
        state_dict = None
        if path_to_weights is not None:
            state_dict = torch.load(path_to_weights, map_location="cpu", weights_only=True)
            task, input_size = state_dict["task"], state_dict["input_size"]
            activation, softplus_beta = state_dict["activation"], state_dict["softplus_beta"]
        if task not in TASK_LABEL:
            raise ValueError(f"unknown task {task!r}")
        self.task = task
        self.input_size = input_size
        self.activation, self.softplus_beta = activation, softplus_beta
        self.feat_extract = DenseNet121(pretrained=pretrained and state_dict is None, activation=activation,
                                        softplus_beta=softplus_beta)
        self.classifier = torch.nn.Linear(self.feat_extract.output_size, 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if state_dict is not None:
            self.feat_extract.load_state_dict(state_dict["feat_extract"])
            self.classifier.load_state_dict(state_dict["classifier"])

    def forward(self, x):
        x = (x.clamp(-1, 1) + 1) / 2
        if self.input_size is not None and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bicubic", align_corners=False).clamp(0, 1)
        return self.classifier(self.feat_extract((x - self.mean) / self.std))
