"""Train a DCGAN on the Abstract Art Gallery dataset (Lab 4, Part 2).

Explicitly covers every item asked in the announcement:
 1. Generator definition         -> models.Generator
 2. Discriminator definition     -> models.Discriminator
 3. Loss function                -> BCEWithLogitsLoss
 4. Weight initialization        -> N(0, 0.02) for both networks
 5. GPU/CPU setting              -> get_device()
 6. DataLoader configuration     -> 64x64 RGB, normalized to [-1, 1]
 7. Optimizers                   -> Adam lr=2e-4, betas=(0.5, 0.999)
 8. Training loop                -> alternating D / G updates
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import make_grid

from common import FIGURES, RESULTS, get_device, save_json, set_seed
from models import Discriminator, Generator, weights_init

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "abstract_art"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
Z_DIM = 100


class ArtDataset(Dataset):
    def __init__(self, root, size=64, transform=None):
        self.paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS)
        if transform is None:
            transform = transforms.Compose([
                transforms.Resize(size),          # shorter side -> size
                transforms.CenterCrop(size),      # center crop to size x size
                transforms.ToTensor(),            # [0, 1]
                transforms.Normalize((0.5,) * 3, (0.5,) * 3),  # [-1, 1]
            ])
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img)


def build_or_load_cache(root, size):
    """Resize the (very large, 12 MP) JPEGs once to a small uint8 array.

    Decoding 4000x3000 JPEGs on every epoch is far too slow on CPU, so we cache
    the 64x64 (or 32x32) center crops in a .npy file under data/ (gitignored).
    """
    root = Path(root)
    cache_path = root.parent / f"abstract_art_cache_{size}.npy"
    if cache_path.exists():
        arr = np.load(cache_path)
        print(f"loaded cache {cache_path} {arr.shape}", flush=True)
        return arr
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    print(f"building {size}x{size} cache from {len(paths)} images (one time)...", flush=True)
    out = []
    tf = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size)])
    for k, p in enumerate(paths):
        try:
            img = Image.open(p)
            img.draft("RGB", (size, size))  # fast JPEG DCT downscale before full decode
            img = tf(img.convert("RGB"))
            out.append(np.asarray(img, dtype=np.uint8))
        except Exception as e:
            print("skip", p.name, e, flush=True)
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(paths)}", flush=True)
    arr = np.stack(out)
    np.save(cache_path, arr)
    print(f"cache saved: {cache_path} {arr.shape}", flush=True)
    return arr


class ArtCache(Dataset):
    """Tensors in [-1, 1] read from the uint8 cache (no JPEG decoding per epoch)."""

    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        x = torch.from_numpy(self.arr[i]).permute(2, 0, 1).float() / 255.0
        return (x - 0.5) / 0.5



def denorm(x):
    return (x.clamp(-1, 1) + 1) / 2


def save_grid(tensor, path, nrow=8, title=None):
    grid = make_grid(denorm(tensor.cpu()), nrow=nrow, padding=2)
    plt.figure(figsize=(nrow, nrow))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


@torch.no_grad()
def d_stats(D, real, fake):
    D.eval()
    px = torch.sigmoid(D(real)).mean().item()
    pg = torch.sigmoid(D(fake)).mean().item()
    D.train()
    return px, pg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--size", type=int, default=64, choices=[32, 64])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--subset", type=int, default=0, help="use only N images (0 = all)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sample-every", type=int, default=5)
    args = ap.parse_args()

    set_seed(42)
    device = get_device()  # GPU setting: CUDA if available, otherwise CPU
    print("device:", device, flush=True)

    ds = ArtCache(build_or_load_cache(DATA_DIR, args.size))
    print("images found:", len(ds), flush=True)
    if args.smoke:
        ds = torch.utils.data.Subset(ds, range(min(128, len(ds))))
    elif args.subset:
        ds = torch.utils.data.Subset(ds, range(min(args.subset, len(ds))))
    # DataLoader configuration (num_workers=0 required on Windows)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    print(f"batches per epoch: {len(loader)}", flush=True)

    # ---- define Generator and Discriminator, initialize weights N(0, 0.02)
    G = Generator(z_dim=Z_DIM, img_size=args.size).to(device)
    D = Discriminator(img_size=args.size).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    # ---- define the loss function (no KL term in a standard GAN: it implicitly
    #      minimizes the Jensen-Shannon divergence through the adversarial game)
    criterion = nn.BCEWithLogitsLoss()

    # ---- define the optimizers (DCGAN paper values)
    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    # fixed noise for comparable samples during training
    torch.manual_seed(0)
    fixed_z = torch.randn(64, Z_DIM, device=device)
    fixed_real = next(iter(loader))[:64].to(device)

    epochs = 1 if args.smoke else args.epochs
    hist = {"d_loss": [], "g_loss": [], "d_x": [], "d_gz": [],
            "iter_d_loss": [], "iter_g_loss": [], "epoch_time_s": []}
    progress = []

    # ---- training loop
    for ep in range(epochs):
        t0 = time.time()
        G.train()
        D.train()
        d_sum = g_sum = 0.0
        n_batches = 0
        for real in loader:
            real = real.to(device)
            b = real.size(0)

            # (a) Discriminator step: maximize log D(x) + log(1 - D(G(z)))
            opt_D.zero_grad()
            z = torch.randn(b, Z_DIM, device=device)
            fake = G(z)
            loss_d = criterion(D(real), torch.ones(b, device=device)) + \
                     criterion(D(fake.detach()), torch.zeros(b, device=device))
            loss_d.backward()
            opt_D.step()

            # (b) Generator step: non-saturating loss, maximize log D(G(z))
            opt_G.zero_grad()
            z = torch.randn(b, Z_DIM, device=device)
            fake = G(z)
            loss_g = criterion(D(fake), torch.ones(b, device=device))
            loss_g.backward()
            opt_G.step()

            d_sum += loss_d.item()
            g_sum += loss_g.item()
            n_batches += 1
            hist["iter_d_loss"].append(loss_d.item())
            hist["iter_g_loss"].append(loss_g.item())

        d_epoch = d_sum / max(n_batches, 1)
        g_epoch = g_sum / max(n_batches, 1)
        with torch.no_grad():
            px, pg = d_stats(D, fixed_real, G(fixed_z))
        hist["d_loss"].append(d_epoch)
        hist["g_loss"].append(g_epoch)
        hist["d_x"].append(px)
        hist["d_gz"].append(pg)
        hist["epoch_time_s"].append(time.time() - t0)
        print(f"epoch {ep + 1:3d}/{epochs} d_loss={d_epoch:.4f} g_loss={g_epoch:.4f} "
              f"D(x)={px:.3f} D(G(z))={pg:.3f} ({hist['epoch_time_s'][-1]:.1f}s)", flush=True)

        if (ep + 1) % args.sample_every == 0 or ep == epochs - 1:
            with torch.no_grad():
                samples = G(fixed_z)
            progress.append({"epoch": ep + 1, "samples": samples.cpu().numpy()})
            save_grid(samples, FIGURES / f"gan_epoch_{ep + 1:03d}.png", 8, f"DCGAN samples - epoch {ep + 1}")
            save_json(RESULTS / "gan.json", {"status": "training", "epochs_done": ep + 1, "history": hist})

    # ---- final evaluation / figures
    with torch.no_grad():
        final_samples = G(fixed_z)
    save_grid(final_samples, FIGURES / "gan_samples.png", 8, "DCGAN generated samples (final)")
    save_grid(fixed_real[:64], FIGURES / "gan_real.png", 8, "Real abstract art images (64x64)")

    # progress strip: all saved epoch grids side by side (8 samples each)
    if progress:
        cols = [denorm(torch.from_numpy(p["samples"][:8])) for p in progress]
        strip = torch.cat([make_grid(c, nrow=8, padding=1) for c in cols], dim=2)
        plt.figure(figsize=(2.2 * len(cols), 2.6))
        plt.imshow(strip.permute(1, 2, 0).numpy())
        plt.axis("off")
        plt.title("generator progress (8 fixed-noise samples per checkpoint): epochs " +
                  ", ".join(str(p["epoch"]) for p in progress))
        plt.tight_layout()
        plt.savefig(FIGURES / "gan_progress.png", dpi=120)
        plt.close()

    ep_axis = np.arange(1, len(hist["d_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(ep_axis, hist["d_loss"], "o-", label="D loss")
    axes[0].plot(ep_axis, hist["g_loss"], "s-", label="G loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("BCEWithLogits loss")
    axes[0].set_title("GAN losses per epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(ep_axis, hist["d_x"], "o-", label="D(x) real")
    axes[1].plot(ep_axis, hist["d_gz"], "s-", label="D(G(z)) fake")
    axes[1].axhline(0.5, color="gray", ls="--", lw=1)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Discriminator output probability")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "gan_losses.png", dpi=130)
    plt.close()

    # pixel statistics generated vs real (simple quantitative comparison)
    g = denorm(final_samples).cpu().numpy()
    r = denorm(fixed_real).cpu().numpy()
    stats = {
        "gen_mean": float(g.mean()), "real_mean": float(r.mean()),
        "gen_std": float(g.std()), "real_std": float(r.std()),
        "gen_brightness_std_across_images": float(g.mean(axis=(1, 2, 3)).std()),
        "real_brightness_std_across_images": float(r.mean(axis=(1, 2, 3)).std()),
        "gen_pixel_std_inside_images": float(g.std(axis=(1, 2, 3)).mean()),
        "real_pixel_std_inside_images": float(r.std(axis=(1, 2, 3)).mean()),
    }

    np.savez_compressed(RESULTS / "gan_samples.npz", samples=final_samples.cpu().numpy(),
                        real=fixed_real.cpu().numpy(), stats=np.array([stats], dtype=object))
    torch.save({"state_dict": G.state_dict(), "z_dim": Z_DIM, "img_size": args.size}, RESULTS / "gan_G.pt")
    torch.save({"state_dict": D.state_dict(), "img_size": args.size}, RESULTS / "gan_D.pt")

    result = {
        "model": "DCGAN",
        "dataset": "Abstract Art Gallery (Kaggle bryanb/abstract-art-gallery)",
        "device": str(device),
        "seed": 42,
        "n_images": len(ds),
        "img_size": args.size,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "z_dim": Z_DIM,
        "architecture": {
            "G": "z100 -> ConvT 4x4 (256) -> 128 -> 64 -> 32 -> 3, BN+ReLU, Tanh%s" % (" -> 64x64" if args.size == 64 else " (32x32)"),
            "D": "3 -> 32 -> 64 -> 128%s -> 1 logit, LeakyReLU(0.2), BN" % (" -> 256" if args.size == 64 else ""),
            "init": "N(0, 0.02)",
            "loss": "BCEWithLogitsLoss (no KL term: a standard GAN minimizes Jensen-Shannon implicitly)",
            "optim": "Adam lr=2e-4, betas=(0.5, 0.999)",
        },
        "history": hist,
        "pixel_stats": stats,
        "final_d_loss": hist["d_loss"][-1],
        "final_g_loss": hist["g_loss"][-1],
        "final_d_x": hist["d_x"][-1],
        "final_d_gz": hist["d_gz"][-1],
        "notes": "Progress samples every %d epochs with fixed noise." % args.sample_every,
    }
    save_json(RESULTS / "gan.json", result)
    print("FINAL d_loss=%.4f g_loss=%.4f D(x)=%.3f D(G(z))=%.3f" %
          (hist["d_loss"][-1], hist["g_loss"][-1], hist["d_x"][-1], hist["d_gz"][-1]), flush=True)
    print("pixel stats:", stats, flush=True)
    print("saved results/gan.json and figures", flush=True)


if __name__ == "__main__":
    main()
