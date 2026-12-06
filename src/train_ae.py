"""Train a fully-connected Auto-Encoder on MNIST (Lab 4, Part 1).

Small hyper-parameter comparison (lr / latent dim), then final training with the
best learning rate at latent_dim=2 (for a directly plottable latent space).
Saves results/ae.json, figures/ae_*.png, results/ae.pt and latent/example arrays.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import FIGURES, RESULTS, encode_all, get_device, mnist_arrays, mnist_loaders, save_json, set_seed
from models import AE

CONFIGS = [
    {"lr": 1e-3, "latent": 2},
    {"lr": 5e-4, "latent": 2},
    {"lr": 1e-3, "latent": 8},
]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for xb, _ in loader:
        xb = xb.to(device)
        recon, _ = model(xb)
        total += F.mse_loss(recon, xb.flatten(1), reduction="sum").item()
        n += xb.size(0) * xb[0].numel()
    return total / n  # mean squared error per pixel


def train_config(cfg, train_loader, test_loader, epochs, device, verbose=True):
    set_seed(42)
    model = AE(cfg["latent"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    hist = {"train_loss": [], "test_loss": [], "epoch_time_s": []}
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for xb, _ in train_loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, _ = model(xb)
            loss = F.mse_loss(recon, xb.flatten(1))
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        tr = total / n
        te = evaluate(model, test_loader, device)
        hist["train_loss"].append(tr)
        hist["test_loss"].append(te)
        hist["epoch_time_s"].append(time.time() - t0)
        if verbose:
            print(f"  epoch {ep + 1:2d}/{epochs} train_mse={tr:.5f} test_mse={te:.5f} ({hist['epoch_time_s'][-1]:.1f}s)", flush=True)
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--sweep-epochs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, no sweep")
    args = ap.parse_args()

    set_seed(42)
    device = get_device()
    print("device:", device, flush=True)

    subset = 512 if args.smoke else None
    train_loader, test_loader = mnist_loaders(batch_size=128, subset=subset)
    print(f"train batches={len(train_loader)} test batches={len(test_loader)}", flush=True)

    sweep = []
    if not args.smoke:
        # The small sweep uses a 10k training subset to stay fast on CPU; the final
        # model is then retrained on the full 60k training set.
        sweep_train, sweep_test = mnist_loaders(batch_size=128, subset=10000)
        print("Hyper-parameter comparison (10k train subset):", flush=True)
        for cfg in CONFIGS:
            print(f" config lr={cfg['lr']} latent={cfg['latent']}", flush=True)
            _, hist = train_config(cfg, sweep_train, sweep_test, args.sweep_epochs, device)
            sweep.append({**cfg, "epochs": args.sweep_epochs,
                          "final_test_mse": hist["test_loss"][-1],
                          "train_loss": hist["train_loss"],
                          "test_loss": hist["test_loss"]})
            save_json(RESULTS / "ae.json", {"sweep": sweep, "status": "sweeping"})

    # Final model: best lr among latent_dim=2 runs (latent 2 is required for the scatter plot)
    lr = 1e-3
    if sweep:
        lat2 = [r for r in sweep if r["latent"] == 2]
        lr = min(lat2, key=lambda r: r["final_test_mse"])["lr"]
    final_cfg = {"lr": lr, "latent": 2}
    epochs = 1 if args.smoke else args.epochs
    print(f"Final training: {final_cfg}, epochs={epochs}", flush=True)
    model, hist = train_config(final_cfg, train_loader, test_loader, epochs, device)

    # --- figures -----------------------------------------------------------
    ep_axis = np.arange(1, len(hist["train_loss"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(ep_axis, hist["train_loss"], "o-", label="train")
    plt.plot(ep_axis, hist["test_loss"], "s-", label="test")
    plt.xlabel("epoch")
    plt.ylabel("MSE per pixel")
    plt.title("AE reconstruction loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "ae_loss.png", dpi=130)
    plt.close()

    if not args.smoke:
        x_test, y_test = mnist_arrays()
        # reconstructions of the first 8 test images
        xb = x_test[:8].to(device)
        with torch.no_grad():
            recon, _ = model(xb)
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
        plt.savefig(FIGURES / "ae_reconstructions.png", dpi=130)
        plt.close()
        np.savez_compressed(RESULTS / "ae_examples.npz", orig=orig, recon=rec)

        # latent space of the whole test set
        z = encode_all(model, x_test)
        np.savez_compressed(RESULTS / "ae_latents.npz", z=z, labels=y_test.numpy())
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(z[:, 0], z[:, 1], c=y_test.numpy(), cmap="tab10", s=2, alpha=0.6)
        plt.colorbar(sc, ticks=range(10), label="digit")
        plt.xlabel("z[0]")
        plt.ylabel("z[1]")
        plt.title("AE latent space (test set, colored by digit)")
        plt.tight_layout()
        plt.savefig(FIGURES / "ae_latent.png", dpi=130)
        plt.close()
        final_test_mse = hist["test_loss"][-1]
    else:
        final_test_mse = hist["test_loss"][-1]

    torch.save({"state_dict": model.state_dict(), "config": final_cfg}, RESULTS / "ae.pt")

    result = {
        "model": "AE",
        "dataset": "MNIST (official, 60k train / 10k test)",
        "device": str(device),
        "seed": 42,
        "architecture": "FC 784-256-64-2-64-256-784, ReLU, sigmoid output, MSE loss, Adam",
        "batch_size": 128,
        "epochs": epochs,
        "sweep": sweep,
        "sweep_train_size": 10000,
        "best_config": final_cfg,
        "history": hist,
        "final_test_mse_per_pixel": final_test_mse,
        "notes": "Latent dim 2 chosen for a directly plottable latent space; latent dim 8 was also tested in the sweep.",
    }
    save_json(RESULTS / "ae.json", result)
    print("FINAL test MSE per pixel:", final_test_mse, flush=True)
    print("saved results/ae.json and figures", flush=True)


if __name__ == "__main__":
    main()
