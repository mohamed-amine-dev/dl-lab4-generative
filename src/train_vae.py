"""Train a Variational Auto-Encoder on MNIST (Lab 4, Part 1).

Loss = BCE reconstruction (summed over pixels) + KL(q(z|x) || N(0,I)).
Small hyper-parameter comparison (lr / latent dim), then final training at
latent_dim=2. Saves results/vae.json, figures/vae_*.png, results/vae.pt.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import FIGURES, RESULTS, encode_all, get_device, mnist_arrays, mnist_loaders, save_json, set_seed
from models import VAE

CONFIGS = [
    {"lr": 1e-3, "latent": 2},
    {"lr": 5e-4, "latent": 2},
    {"lr": 1e-3, "latent": 8},
]


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns mean per-image total / reconstruction / KL losses."""
    model.eval()
    tot = {"total": 0.0, "recon": 0.0, "kl": 0.0, "mse": 0.0}
    n = 0
    for xb, _ in loader:
        xb = xb.to(device)
        recon, mu, logvar, _ = model(xb)
        loss, bce, kl = model.loss(xb, recon, mu, logvar)
        tot["total"] += loss.item()
        tot["recon"] += bce.item()
        tot["kl"] += kl.item()
        tot["mse"] += torch.mean((recon - xb.flatten(1)) ** 2).item() * xb.size(0)
        n += xb.size(0)
    return {k: v / n for k, v in tot.items()}


def train_config(cfg, train_loader, test_loader, epochs, device, verbose=True):
    set_seed(42)
    model = VAE(cfg["latent"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    keys = ["total", "recon", "kl", "mse"]
    hist = {**{f"train_{k}": [] for k in keys}, **{f"test_{k}": [] for k in keys}, "epoch_time_s": []}
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        sums = {k: 0.0 for k in keys}
        n = 0
        for xb, _ in train_loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, mu, logvar, _ = model(xb)
            loss, bce, kl = model.loss(xb, recon, mu, logvar)
            loss.backward()
            opt.step()
            sums["total"] += loss.item()
            sums["recon"] += bce.item()
            sums["kl"] += kl.item()
            n += xb.size(0)
        for k in keys:
            hist[f"train_{k}"].append(sums[k] / n)
        te = evaluate(model, test_loader, device)
        for k in keys:
            hist[f"test_{k}"].append(te[k])
        hist["epoch_time_s"].append(time.time() - t0)
        if verbose:
            print(f"  epoch {ep + 1:2d}/{epochs} train_total={hist['train_total'][-1]:.1f} "
                  f"test_total={te['total']:.1f} test_recon={te['recon']:.1f} test_kl={te['kl']:.1f} "
                  f"({hist['epoch_time_s'][-1]:.1f}s)", flush=True)
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--sweep-epochs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    device = get_device()
    print("device:", device, flush=True)

    subset = 512 if args.smoke else None
    train_loader, test_loader = mnist_loaders(batch_size=128, subset=subset)
    print(f"train batches={len(train_loader)} test batches={len(test_loader)}", flush=True)

    sweep = []
    if not args.smoke:
        # Small sweep on a 10k training subset for speed on CPU; final run uses all 60k.
        sweep_train, sweep_test = mnist_loaders(batch_size=128, subset=10000)
        print("Hyper-parameter comparison (10k train subset):", flush=True)
        for cfg in CONFIGS:
            print(f" config lr={cfg['lr']} latent={cfg['latent']}", flush=True)
            _, hist = train_config(cfg, sweep_train, sweep_test, args.sweep_epochs, device)
            sweep.append({**cfg, "epochs": args.sweep_epochs,
                          "final_test_total": hist["test_total"][-1],
                          "final_test_recon": hist["test_recon"][-1],
                          "final_test_kl": hist["test_kl"][-1],
                          "test_total": hist["test_total"]})
            save_json(RESULTS / "vae.json", {"sweep": sweep, "status": "sweeping"})

    lr = 1e-3
    if sweep:
        lat2 = [r for r in sweep if r["latent"] == 2]
        lr = min(lat2, key=lambda r: r["final_test_total"])["lr"]
    final_cfg = {"lr": lr, "latent": 2}
    epochs = 1 if args.smoke else args.epochs
    print(f"Final training: {final_cfg}, epochs={epochs}", flush=True)
    model, hist = train_config(final_cfg, train_loader, test_loader, epochs, device)

    ep_axis = np.arange(1, len(hist["train_total"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(axes, [("total", "total loss"), ("recon", "reconstruction (BCE)"), ("kl", "KL divergence")]):
        ax.plot(ep_axis, hist[f"train_{key}"], "o-", label="train")
        ax.plot(ep_axis, hist[f"test_{key}"], "s-", label="test")
        ax.set_xlabel("epoch")
        ax.set_title(f"VAE {title}")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "vae_loss.png", dpi=130)
    plt.close()

    if not args.smoke:
        x_test, y_test = mnist_arrays()
        xb = x_test[:8].to(device)
        with torch.no_grad():
            recon, _, _, _ = model(xb)
        orig = xb.cpu().numpy().reshape(-1, 28, 28)
        rec = recon.cpu().numpy().reshape(-1, 28, 28)
        fig, axes = plt.subplots(2, 8, figsize=(12, 3.2))
        for i in range(8):
            axes[0, i].imshow(orig[i], cmap="gray")
            axes[1, i].imshow(rec[i], cmap="gray")
            axes[0, i].axis("off")
            axes[1, i].axis("off")
        axes[0, 0].set_title("original", loc="left")
        axes[1, 0].set_title("reconstructed", loc="left")
        plt.tight_layout()
        plt.savefig(FIGURES / "vae_reconstructions.png", dpi=130)
        plt.close()
        np.savez_compressed(RESULTS / "vae_examples.npz", orig=orig, recon=rec)

        # samples from the prior z ~ N(0, I)
        torch.manual_seed(0)
        z_prior = torch.randn(64, 2)
        samples = model.decode(z_prior.to(device)).cpu().numpy().reshape(-1, 28, 28)
        # 2D latent grid walk over [-2, 2] x [-2, 2]
        g = np.linspace(-2, 2, 8)
        zs = np.array([[a, b] for b in g for a in g], dtype=np.float32)
        grid = model.decode(torch.from_numpy(zs).to(device)).cpu().numpy().reshape(-1, 28, 28)
        np.savez_compressed(RESULTS / "vae_samples.npz", prior=samples, grid=grid)

        fig, axes = plt.subplots(8, 8, figsize=(8, 8))
        for i in range(64):
            axes[i // 8, i % 8].imshow(samples[i], cmap="gray")
            axes[i // 8, i % 8].axis("off")
        plt.suptitle("VAE samples from prior N(0, I)")
        plt.tight_layout()
        plt.savefig(FIGURES / "vae_samples.png", dpi=130)
        plt.close()

        fig, axes = plt.subplots(8, 8, figsize=(8, 8))
        for i in range(64):
            axes[i // 8, i % 8].imshow(grid[i], cmap="gray")
            axes[i // 8, i % 8].axis("off")
        plt.suptitle("VAE decoder on a 2D latent grid [-2, 2] (x = z0, y = z1)")
        plt.tight_layout()
        plt.savefig(FIGURES / "vae_latent_grid.png", dpi=130)
        plt.close()

        # latent space of the test set (mu)
        z = encode_all(model, x_test, is_vae=True)
        np.savez_compressed(RESULTS / "vae_latents.npz", z=z, labels=y_test.numpy())
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(z[:, 0], z[:, 1], c=y_test.numpy(), cmap="tab10", s=2, alpha=0.6)
        plt.colorbar(sc, ticks=range(10), label="digit")
        plt.xlabel("z[0]")
        plt.ylabel("z[1]")
        plt.title("VAE latent space (test set, colored by digit)")
        plt.tight_layout()
        plt.savefig(FIGURES / "vae_latent.png", dpi=130)
        plt.close()

    torch.save({"state_dict": model.state_dict(), "config": final_cfg}, RESULTS / "vae.pt")

    result = {
        "model": "VAE",
        "dataset": "MNIST (official, 60k train / 10k test)",
        "device": str(device),
        "seed": 42,
        "architecture": "FC encoder 784-256-64 -> (mu, logvar) of dim 2, decoder 2-64-256-784, ReLU, sigmoid, BCE(sum)+KL, Adam",
        "batch_size": 128,
        "epochs": epochs,
        "sweep": sweep,
        "sweep_train_size": 10000,
        "best_config": final_cfg,
        "history": hist,
        "final_test_total": hist["test_total"][-1],
        "final_test_recon": hist["test_recon"][-1],
        "final_test_kl": hist["test_kl"][-1],
        "final_test_mse_per_pixel": hist["test_mse"][-1],
        "notes": "Losses are per image (BCE summed over 784 pixels + KL). Latent dim 2 chosen for direct plotting.",
    }
    save_json(RESULTS / "vae.json", result)
    print("FINAL test total/recon/KL:", result["final_test_total"], result["final_test_recon"], result["final_test_kl"], flush=True)
    print("saved results/vae.json and figures", flush=True)


if __name__ == "__main__":
    main()
