"""Shared utilities: seeding, device, MNIST loaders, small IO helpers."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for p in (DATA, RESULTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(path, obj):
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(str(type(o)))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def mnist_loaders(batch_size=128, num_workers=0, subset=None):
    """Official MNIST with pixel values in [0,1]. Downloads via torchvision if needed."""
    tf = transforms.ToTensor()
    train = datasets.MNIST(DATA / "mnist", train=True, download=True, transform=tf)
    test = datasets.MNIST(DATA / "mnist", train=False, download=True, transform=tf)
    if subset:
        train = torch.utils.data.Subset(train, range(min(subset, len(train))))
        test = torch.utils.data.Subset(test, range(min(subset, len(test))))
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader


def mnist_arrays():
    """Whole test set as float tensors in [0,1] plus labels (for latent plots)."""
    ds = datasets.MNIST(DATA / "mnist", train=False, download=False, transform=transforms.ToTensor())
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = torch.tensor([ds[i][1] for i in range(len(ds))])
    return x, y


@torch.no_grad()
def encode_all(model, x, batch_size=512, is_vae=False):
    model.eval()
    zs = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        if is_vae:
            mu, _ = model.encode(xb)
            zs.append(mu)
        else:
            zs.append(model.encoder(xb.flatten(1)))
    return torch.cat(zs).numpy()
