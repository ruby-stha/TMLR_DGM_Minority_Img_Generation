"""Shared parts of the Co-occurrence MNIST checks: reading a generated folder, and the per-cell digit classifier (oracle)
that checks whether generated images show the requested digits."""

import csv
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(1, str(Path(__file__).resolve().parents[2]))

from data.cooccurrence_1x2 import TEST_FILES

CELL = 32
CELL_PAD = 2


class CellCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, 10),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def load_classifier(path: Path, device: torch.device) -> CellCNN:
    model = CellCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def split_cells(images: Tensor) -> Tensor:
    # [N, 1, 32, 64] -> [2N, 1, 28, 28], left cell first; the centre crop removes the padding around each MNIST digit
    n, _, h, w = images.shape
    rows, cols = h // CELL, w // CELL
    cells = images.reshape(n, 1, rows, CELL, cols, CELL).permute(0, 2, 4, 1, 3, 5)
    cells = cells.reshape(n * rows * cols, 1, CELL, CELL)
    return cells[..., CELL_PAD:CELL - CELL_PAD, CELL_PAD:CELL - CELL_PAD]


@torch.no_grad()
def predict_cells(model: nn.Module, images: Tensor, batch_size: int = 1024) -> Tensor:
    """Images in [0, 1] -> predicted digit per cell, shape [N, 2] (left, right)."""
    device = next(model.parameters()).device
    n_cells = (images.shape[-2] // CELL) * (images.shape[-1] // CELL)
    preds = [model(split_cells(images[i:i + batch_size].to(device))).argmax(1).cpu()
             for i in range(0, len(images), batch_size)]
    return torch.cat(preds).reshape(-1, n_cells)


def generated_groups(folder: Path) -> dict[str, list[dict]]:
    """Rows of <folder>/generated.csv by test file (maj, min_subset0, ...), with absolute image paths."""
    groups = {name: [] for name in TEST_FILES}
    with open(folder / "generated.csv", newline="") as f:
        for r in csv.DictReader(f):
            name = "maj" if r["group"] == "maj" else f"min_subset{r['subset']}"
            groups[name].append(r | {"path": str(folder / r["path"])})
    return {name: rows for name, rows in groups.items() if rows}


def real_paths(data_root: Path, file: str) -> list[str]:
    with open(data_root / "splits" / file, newline="") as f:
        return [str(data_root / r["path"]) for r in csv.DictReader(f)]
