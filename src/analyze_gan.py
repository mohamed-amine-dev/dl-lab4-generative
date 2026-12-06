"""Quantitative quality check + side-by-side figure for the trained GAN.

The tool cannot visually inspect images, so this computes objective proxies
(sharpness, edge density, colourfulness, diversity) and prints coarse ASCII
previews. Results are merged into results/gan.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"


def sharpness(x):
    """Mean absolute Laplacian of luminance (higher = sharper / more high-frequency)."""
    g = x.mean(axis=1)
    return float(np.abs(laplace(g, mode="nearest")).mean())


def edge_density(x, thr=0.08):
    g = x.mean(axis=1)
    gx = np.abs(np.diff(g, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(g, axis=1)).mean(axis=(1, 2))
    return float(((gx + gy) / 2 > thr).mean())


def colorfulness(x):
    """Hasler-Suesstrunk style colourfulness on [0,1] images."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std(axis=(1, 2)) ** 2 + yb.std(axis=(1, 2)) ** 2).mean())


def diversity(x, n=32):
    """Mean pairwise L1 distance between images (higher = more varied outputs)."""
    x = x[:n].reshape(n, -1)
    d = np.abs(x[:, None, :] - x[None, :, :]).mean(axis=2)
    iu = np.triu_indices(n, k=1)
    return float(d[iu].mean())


def ascii_preview(img, w=24, h=12):
    g = img.mean(axis=0)
    hh, ww = g.shape
    rows = []
    chars = " .:-=+*#%@"
    for i in range(h):
        y0, y1 = int(i * hh / h), int((i + 1) * hh / h)
        line = ""
        for j in range(w):
            x0, x1 = int(j * ww / w), int((j + 1) * ww / w)
            v = g[y0:y1, x0:x1].mean()
            line += chars[min(len(chars) - 1, int(v * len(chars)))]
        rows.append(line)
    return "\n".join(rows)


def main():
    d = np.load(RESULTS / "gan_samples.npz", allow_pickle=True)
    gen, real = d["samples"], d["real"]
    gen01 = (np.clip(gen, -1, 1) + 1) / 2
    real01 = (np.clip(real, -1, 1) + 1) / 2

    q = {
        "gen_sharpness": sharpness(gen01), "real_sharpness": sharpness(real01),
        "gen_edge_density": edge_density(gen01), "real_edge_density": edge_density(real01),
        "gen_colorfulness": colorfulness(gen01), "real_colorfulness": colorfulness(real01),
        "gen_diversity_l1": diversity(gen01), "real_diversity_l1": diversity(real01),
    }
    print(json.dumps(q, indent=2))

    # side-by-side grid: 8x8 generated | 8x8 real
    def to_grid(x):
        return x.reshape(8, 8, 3, x.shape[-2], x.shape[-1]).transpose(0, 3, 1, 4, 2).reshape(
            8 * x.shape[-2], 8 * x.shape[-1], 3)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(to_grid(gen01)); axes[0].set_title("Generated (DCGAN, 32x32)")
    axes[1].imshow(to_grid(real01)); axes[1].set_title("Real (32x32 crops)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES / "gan_generated_vs_real.png", dpi=130)
    plt.close()

    print("\nGenerated samples (coarse luminance preview):")
    for i in range(2):
        print(f"\n[generated {i}]\n" + ascii_preview(gen01[i]))
    print("\nReal samples (coarse luminance preview):")
    for i in range(2):
        print(f"\n[real {i}]\n" + ascii_preview(real01[i]))

    g = json.loads((RESULTS / "gan.json").read_text(encoding="utf-8"))
    g["quality_metrics"] = q
    g["architecture"]["G"] = ("z100 -> ConvT 4x4 (256) -> 128 -> 64 -> 32 -> 3 (Tanh), BN+ReLU, "
                              "output %dx%d" % (g["img_size"], g["img_size"]))
    g["architecture"]["D"] = "3 -> 32 -> 64 -> 128 -> 1 logit, LeakyReLU(0.2), BN"
    (RESULTS / "gan.json").write_text(json.dumps(g, indent=2), encoding="utf-8")
    print("\nupdated results/gan.json and figures/gan_generated_vs_real.png")


if __name__ == "__main__":
    main()
