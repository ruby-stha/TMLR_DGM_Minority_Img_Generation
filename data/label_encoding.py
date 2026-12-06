import torch


def encode_labels(labels: torch.Tensor, label_encoding: str = "raw", n_classes: int = 10) -> torch.Tensor:
    """Labels as fed to a conditional model: raw class values (as in CMNIST), or one one-hot block of n_classes per label."""
    if label_encoding == "raw":
        return labels
    if label_encoding == "onehot":
        return torch.nn.functional.one_hot(labels.long(), n_classes).flatten(1).float()
    raise ValueError(f"unknown label_encoding {label_encoding}")
