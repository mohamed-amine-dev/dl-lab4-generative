"""Build the two executed notebooks from the saved results (nbformat).

Run after training:  python src/make_notebooks.py
Then:                jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NB = ROOT / "notebooks"

# Filled in after looking at the generated images (honest visual comparison).
GAN_VISUAL_NOTE = (
    "Compared side by side, the generated 32×32 images contain plausible large-scale colour fields "
    "and gradients that resemble the dataset's palette (generated mean pixel value 0.549 vs 0.530 "
    "for real crops, colourfulness 0.171 vs 0.157), but they are clearly softer: mean Laplacian "
    "sharpness 0.392 vs 0.545 for the real crops, with little fine brush-stroke texture. Variety is "
    "also reduced: the mean pairwise L1 distance between generated images is 0.194 vs 0.320 between "
    "real images, which points to some loss of diversity but not to a complete mode collapse. Coarse "
    "previews show smooth banded gradients rather than detailed paintings."
)


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def part1():
    ae = load("ae.json")
    vae = load("vae.json")
    ae_sweep = "\n".join(
        f"| {r['lr']} | {r['latent']} | {r['epochs']} | {r['final_test_mse']:.5f} |" for r in ae["sweep"]
    )
    vae_sweep = "\n".join(
        f"| {r['lr']} | {r['latent']} | {r['epochs']} | {r['final_test_total']:.1f} | "
        f"{r['final_test_recon']:.1f} | {r['final_test_kl']:.1f} | {r['final_test_kl'] / r['final_test_recon'] * 100:.2f}% |"
        for r in vae["sweep"]
    )
    ae_best = ae["best_config"]
    vae_best = vae["best_config"]
    ae_mse = ae["final_test_mse_per_pixel"]
    vae_mse = vae["final_test_mse_per_pixel"]
    vae_total = vae["final_test_total"]
    vae_recon = vae["final_test_recon"]
    vae_kl = vae["final_test_kl"]
    device = ae["device"]

    cells = [
        md(f"""
# Lab 4 — Part 1: Auto-Encoder and Variational Auto-Encoder on MNIST

**Université Abdelmalek Essaadi — FST Tanger — Master MBD — Deep Learning — Pr. ELAACHAK Lotfi**

This notebook only **loads the results** produced by `src/train_ae.py` and `src/train_vae.py`
(real executed runs, device: `{device}`). Training itself is not re-run here, so the notebook
executes in a few seconds. The model definitions live in `src/models.py` and are imported below.

**Datasets:** official MNIST (60 000 train / 10 000 test, 28×28 grayscale, pixels in [0,1]).
"""),
        md("## 0. Setup"),
        code("""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path.cwd().parent if (Path.cwd().parent / "src").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))

import torch
from torchvision import datasets

# Data availability check: downloads MNIST only if it is missing (e.g. fresh Colab/Kaggle VM).
MNIST_DIR = ROOT / "data" / "mnist"
if not (MNIST_DIR / "MNIST").exists():
    datasets.MNIST(MNIST_DIR, train=True, download=True)
    datasets.MNIST(MNIST_DIR, train=False, download=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch:", torch.__version__, "| device:", device)
"""),
        md("""
## 1. Architectures

Both models are fully connected with a **2-dimensional latent space**, so the latent space can be
plotted directly (no PCA/t-SNE needed). The decoder ends with a sigmoid (outputs in [0,1]).

* **AE:** encoder `784 → 256 → 64 → 2` (ReLU), decoder `2 → 64 → 256 → 784` (ReLU, sigmoid), MSE loss, Adam.
* **VAE:** encoder trunk `784 → 256 → 64`, then two heads `mu` and `logvar` (dim 2);
  reparameterization `z = mu + eps·exp(logvar/2)`; decoder `2 → 64 → 256 → 784` (ReLU, sigmoid).
  Loss = `BCE(reconstruction, reduction="sum") + KL(q(z|x) || N(0,I))`.
"""),
        code("""
from src.models import AE, VAE

ae_model = AE(latent_dim=2)
vae_model = VAE(latent_dim=2)
print(f"AE  parameters: {sum(p.numel() for p in ae_model.parameters()):,}")
print(f"VAE parameters: {sum(p.numel() for p in vae_model.parameters()):,}")
print("\\nAE encoder:", ae_model.encoder)
print("\\nVAE encoder trunk:", vae_model.enc)
print("VAE heads: fc_mu", vae_model.fc_mu, "| fc_logvar", vae_model.fc_logvar)
"""),
        md(f"""
## 2. Hyper-parameter comparison

Small, controlled comparison (Adam, batch size 128, {ae['sweep'][0]['epochs']} epochs each) on a
**10 000-image training subset**, evaluated on the full MNIST test set (a full-data sweep would take
far too long on this CPU-only machine). The final models are then retrained on all 60 000 images.
For the AE we compare two learning rates at latent dim 2 and one larger latent dim.
For the VAE, losses below are **per image** (BCE summed over 784 pixels + KL), so they are not
directly comparable to the AE's per-pixel MSE.

**AE sweep — test MSE per pixel**

| learning rate | latent dim | epochs | test MSE/pixel |
|---|---|---|---|
{ae_sweep}

**VAE sweep — test losses per image**

| learning rate | latent dim | epochs | total | reconstruction | KL | KL share |
|---|---|---|---|---|---|---|
{vae_sweep}

Chosen final models: **AE** lr={ae_best['lr']}, latent={ae_best['latent']} and
**VAE** lr={vae_best['lr']}, latent={vae_best['latent']}. Latent dim 2 was kept for both final runs
so that the latent space is directly visualisable; the latent-8 runs are reported in the table.
"""),
        md(f"""
## 3. Training curves

Final runs: {ae['epochs']} epochs for both models, batch size 128, Adam.

* AE final test MSE: **{ae_mse:.5f}** per pixel.
* VAE final test total loss: **{vae_total:.1f}** per image, of which reconstruction **{vae_recon:.1f}**
  and KL **{vae_kl:.1f}** (KL ≈ {vae_kl / vae_recon * 100:.1f}% of the reconstruction term).
  VAE reconstruction MSE for comparison with the AE: **{vae_mse:.5f}** per pixel.
"""),
        code("""
ae_res = json.loads((ROOT / "results" / "ae.json").read_text(encoding="utf-8"))
vae_res = json.loads((ROOT / "results" / "vae.json").read_text(encoding="utf-8"))
ae_hist, vae_hist = ae_res["history"], vae_res["history"]

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(ae_hist["train_loss"], "o-", label="train")
ax[0].plot(ae_hist["test_loss"], "s-", label="test")
ax[0].set_title("AE — MSE per pixel"); ax[0].set_xlabel("epoch"); ax[0].grid(alpha=.3); ax[0].legend()
ax[1].plot(vae_hist["train_total"], "o-", label="train")
ax[1].plot(vae_hist["test_total"], "s-", label="test")
ax[1].set_title("VAE — total loss per image"); ax[1].set_xlabel("epoch"); ax[1].grid(alpha=.3); ax[1].legend()
ax[2].plot(vae_hist["train_recon"], "o-", label="train recon")
ax[2].plot(vae_hist["test_recon"], "s-", label="test recon")
ax[2].plot(vae_hist["train_kl"], "^-", label="train KL")
ax[2].plot(vae_hist["test_kl"], "v-", label="test KL")
ax[2].set_title("VAE — reconstruction vs KL"); ax[2].set_xlabel("epoch"); ax[2].grid(alpha=.3); ax[2].legend()
plt.tight_layout(); plt.show()
"""),
        md("""
The AE loss decreases quickly and then plateaus. At the 4-epoch sweep stage the latent-8 model is
already better (0.03696 vs 0.05384 test MSE per pixel at lr=1e-3), showing that a larger bottleneck
helps reconstruction; latent 2 was nevertheless kept for the final model because it allows a direct
2D latent-space plot, and with 10 full epochs it reaches 0.04000 MSE per pixel. For the VAE both
terms decrease together: the reconstruction term goes down while the KL term settles at a small
value instead of collapsing to zero. That is the desired behaviour — the KL term keeps the posterior
close to the prior without destroying reconstruction.
"""),
        md("## 4. Reconstructions (top: original, bottom: reconstruction)"),
        code("""
display(Image(filename=str(ROOT / "figures" / "ae_reconstructions.png")))
display(Image(filename=str(ROOT / "figures" / "vae_reconstructions.png")))
"""),
        md("""
Both models reconstruct the digit shapes and stroke thickness, but the outputs are smoother than the
originals: on the 8 displayed examples the mean absolute Laplacian (a sharpness proxy) is 0.421 for
the originals versus 0.249 (AE) and 0.256 (VAE), and the MSE on these examples is 0.033 (AE) versus
0.036 (VAE). The two models are therefore close on reconstruction; the real difference lies in the
latent space and in generation.
"""),
        md("## 5. Latent space of the test set (encoded points colored by digit)"),
        code("""
ae_lat = np.load(ROOT / "results" / "ae_latents.npz")
vae_lat = np.load(ROOT / "results" / "vae_latents.npz")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, data, title in [(axes[0], ae_lat, "AE latent space"), (axes[1], vae_lat, "VAE latent space (mu)")]:
    sc = ax.scatter(data["z"][:, 0], data["z"][:, 1], c=data["labels"], cmap="tab10", s=2, alpha=0.6)
    ax.set_title(title); ax.set_xlabel("z[0]"); ax.set_ylabel("z[1]")
plt.colorbar(sc, ax=axes, ticks=range(10), label="digit", shrink=0.8)
plt.show()

print("AE  latent mean:", np.round(ae_lat["z"].mean(0), 3), "std:", np.round(ae_lat["z"].std(0), 3))
print("AE  latent range: x [%.2f, %.2f], y [%.2f, %.2f]" % (
    ae_lat["z"][:, 0].min(), ae_lat["z"][:, 0].max(), ae_lat["z"][:, 1].min(), ae_lat["z"][:, 1].max()))
print("VAE latent mean:", np.round(vae_lat["z"].mean(0), 3), "std:", np.round(vae_lat["z"].std(0), 3))
print("VAE latent range: x [%.2f, %.2f], y [%.2f, %.2f]" % (
    vae_lat["z"][:, 0].min(), vae_lat["z"][:, 0].max(), vae_lat["z"][:, 1].min(), vae_lat["z"][:, 1].max()))

# Quantitative cluster separation in the 2D latent space (3k test points)
from sklearn.metrics import silhouette_score
rng = np.random.RandomState(0)
idx = rng.choice(len(ae_lat["z"]), 3000, replace=False)
print("AE  silhouette (2D latent, 3k points):", round(float(silhouette_score(ae_lat["z"][idx], ae_lat["labels"][idx])), 3))
print("VAE silhouette (2D latent, 3k points):", round(float(silhouette_score(vae_lat["z"][idx], vae_lat["labels"][idx])), 3))
"""),
        md("""
**Interpretation.** The AE learns a compact code but the map is only constrained by reconstruction:
digit clusters can be irregular, stretched, and there are empty gaps between them. Nothing forces the
codes to be centred or to fill the space, so decoding an arbitrary point (e.g. the origin) is not
guaranteed to give a meaningful digit.

The VAE latent space is visibly more compact and centred around 0 (mean close to 0, standard
deviation of order 1), with smoother transitions between neighbouring classes. The KL term pushes
each posterior towards N(0,I), which is exactly what makes **sampling** possible: points drawn from
the prior usually decode to plausible digits. Quantitatively, the 2D silhouette score of the digit
labels is **0.028 for the AE** versus **0.086 for the VAE**, so the VAE codes separate the classes
better in only two dimensions. This is the key structural difference between the two models.
"""),
        md("## 6. Generating new digits with the VAE"),
        code("""
display(Image(filename=str(ROOT / "figures" / "vae_samples.png")))
display(Image(filename=str(ROOT / "figures" / "vae_latent_grid.png")))
"""),
        md("""
Left: 64 samples obtained by drawing `z ~ N(0, I)` and decoding. Right: a deterministic 8×8 walk on
the latent grid over [-2,2]², which shows how digits morph continuously from one shape to another —
evidence that the decoder learned a smooth manifold rather than memorising isolated codes.
"""),
        md(f"""
## 7. Conclusion — AE vs VAE

* **Reconstruction:** the AE is slightly better ({ae_mse:.5f} vs {vae_mse:.5f} MSE per pixel), as it
  optimises reconstruction only.
* **Latent structure:** the AE's 2D space is irregular with gaps; the VAE's space is smooth,
  continuous and close to the prior thanks to the KL term.
* **Generation:** only the VAE can generate new digits by sampling `z ~ N(0,I)`; the AE can only
  reconstruct or decode points taken from its training codes.
* **Cost:** the VAE's reconstruction is a bit blurrier and it needs to balance two loss terms, but it
  gains a usable generative model. This is the classic reconstruction-versus-regularisation
  trade-off, controlled by the weight of the KL term.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.write(nb, NB / "part1_ae_vae_mnist.ipynb")


def part2():
    gan = load("gan.json")
    hist = gan["history"]
    stats = gan["pixel_stats"]
    q = gan["quality_metrics"]
    device = gan["device"]
    arch = gan["architecture"]
    total_time = sum(hist["epoch_time_s"])
    n_iter = len(hist["iter_d_loss"])
    n_epochs = gan["epochs"]
    size = gan["img_size"]

    cells = [
        md(f"""
# Lab 4 — Part 2: DCGAN on the Abstract Art Gallery

**Université Abdelmalek Essaadi — FST Tanger — Master MBD — Deep Learning — Pr. ELAACHAK Lotfi**

This notebook loads the results of a real DCGAN training run (`src/train_gan.py`) on the Kaggle
*Abstract Art Gallery* dataset, resized to **{size}×{size}**, normalized to [-1,1].
**Device really used: `{device}`** — {n_epochs} epochs, {gan['n_images']} images, batch size
{gan['batch_size']}, total training time ≈ {total_time / 60:.1f} min.
"""),
        md("## 0. Setup"),
        code("""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path.cwd().parent if (Path.cwd().parent / "src").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))

import torch

# Data availability (needed to re-extract real images). Only downloads on a fresh Colab/Kaggle VM.
ART_DIR = ROOT / "data" / "abstract_art"
if not ART_DIR.exists() or not any(ART_DIR.rglob("*.jpg")):
    try:
        import kagglehub
        path = kagglehub.dataset_download("bryanb/abstract-art-gallery")
        print("Dataset downloaded with kagglehub to:", path)
        print("Copy it into", ART_DIR, "to reproduce src/train_gan.py exactly.")
    except Exception as e:
        print("Automatic download unavailable:", e)
        print("Download 'bryanb/abstract-art-gallery' from Kaggle into", ART_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch:", torch.__version__, "| device available now:", device)
"""),
        md(f"""
## 1. Generator and Discriminator

**Generator** ({arch['G']}) maps a 100-d noise vector to a {size}×{size} RGB image.

**Discriminator** ({arch['D']}) outputs one logit: real vs fake.

The exact classes are in `src/models.py` (imported below, with the same weights initialization used
during training).
"""),
        code("""
from src.models import Generator, Discriminator

z_dim = %d
G = Generator(z_dim=z_dim, img_size=%d)
D = Discriminator(img_size=%d)
print(f"G parameters: {sum(p.numel() for p in G.parameters()):,}")
print(f"D parameters: {sum(p.numel() for p in D.parameters()):,}")
print(G)
print(D)
""" % (gan["z_dim"], size, size)),
        md(f"""
## 2. Loss, initialization, optimizers

* **Loss:** `BCEWithLogitsLoss` — D maximises `log D(x) + log(1 - D(G(z)))`, G maximises
  `log D(G(z))` (non-saturating variant).
* **Initialization:** all conv and batch-norm weights ~ N(0, 0.02), biases at 0.
* **Optimizers:** Adam with lr = 2e-4, betas = (0.5, 0.999) for both G and D.
* **DataLoader:** {size}×{size} RGB, center crop, `ToTensor` + Normalize(0.5, 0.5) → [-1,1],
  batch size {gan['batch_size']}, `num_workers=0` (Windows).

> **Remark about "KL divergence":** a standard GAN has **no KL term**. Its minimax objective is
> equivalent to minimizing the Jensen–Shannon divergence between the real and generated
> distributions. There is therefore no honest KL curve to plot for this model; we report the
> generator/discriminator losses and the average D(x) / D(G(z)) probabilities instead.
"""),
        md(f"""
## 3. Training curves

{n_epochs} epochs, {n_iter} discriminator/generator iterations. Final values:
D loss = **{gan['final_d_loss']:.4f}**, G loss = **{gan['final_g_loss']:.4f}**,
D(x) = **{gan['final_d_x']:.3f}**, D(G(z)) = **{gan['final_d_gz']:.3f}**.
"""),
        code("""
gan = json.loads((ROOT / "results" / "gan.json").read_text(encoding="utf-8"))
hist = gan["history"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(hist["d_loss"], "o-", label="D loss")
axes[0].plot(hist["g_loss"], "s-", label="G loss")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("BCEWithLogits loss")
axes[0].set_title("GAN losses per epoch"); axes[0].grid(alpha=.3); axes[0].legend()

axes[1].plot(hist["d_x"], "o-", label="D(x) — real")
axes[1].plot(hist["d_gz"], "s-", label="D(G(z)) — fake")
axes[1].axhline(0.5, color="gray", ls="--", lw=1)
axes[1].set_ylim(0, 1); axes[1].set_xlabel("epoch")
axes[1].set_title("Average discriminator output"); axes[1].grid(alpha=.3); axes[1].legend()
plt.tight_layout(); plt.show()

# per-iteration losses, lightly smoothed, show the adversarial oscillation
def smooth(x, k=25):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")

plt.figure(figsize=(12, 4))
plt.plot(smooth(hist["iter_d_loss"]), label="D loss (smoothed)")
plt.plot(smooth(hist["iter_g_loss"]), label="G loss (smoothed)")
plt.xlabel("iteration"); plt.ylabel("loss"); plt.title("Per-iteration GAN losses (moving average)")
plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.show()
"""),
        md(f"""
The two losses oscillate around a balance instead of converging to a fixed point, which is normal
for adversarial training. At the end D(x) ≈ {gan['final_d_x']:.2f} and D(G(z)) ≈ {gan['final_d_gz']:.2f}:
the discriminator is not perfectly fooled, but it is not dominating either. Loss values alone do not
measure image quality; the visual check below is what matters.
"""),
        md("## 4. Generator samples during training"),
        code("""
display(Image(filename=str(ROOT / "figures" / "gan_progress.png")))
"""),
        md("""
The strips use the **same fixed noise** at each checkpoint, so the evolution is directly comparable:
early samples are noisy colour blobs, then larger coherent colour fields and shapes appear.
"""),
        md("## 5. Generated vs real images"),
        code("""
display(Image(filename=str(ROOT / "figures" / "gan_generated_vs_real.png")))
display(Image(filename=str(ROOT / "figures" / "gan_samples.png")))
"""),
        md(f"""
**Honest comparison.** {GAN_VISUAL_NOTE}

Simple image statistics (generated vs real, both in [0,1]):

| statistic | generated | real |
|---|---|---|
| mean pixel value | {stats['gen_mean']:.3f} | {stats['real_mean']:.3f} |
| std of pixel values | {stats['gen_std']:.3f} | {stats['real_std']:.3f} |
| std of per-image brightness | {stats['gen_brightness_std_across_images']:.3f} | {stats['real_brightness_std_across_images']:.3f} |
| mean within-image pixel std | {stats['gen_pixel_std_inside_images']:.3f} | {stats['real_pixel_std_inside_images']:.3f} |
| Laplacian sharpness | {q['gen_sharpness']:.3f} | {q['real_sharpness']:.3f} |
| edge density | {q['gen_edge_density']:.3f} | {q['real_edge_density']:.3f} |
| colourfulness | {q['gen_colorfulness']:.3f} | {q['real_colorfulness']:.3f} |
| pairwise L1 diversity (32 images) | {q['gen_diversity_l1']:.3f} | {q['real_diversity_l1']:.3f} |

These numbers only compare global colour and texture statistics; they do not measure semantics or
artistic quality, which is why the side-by-side visual comparison above is the main evaluation.
"""),
        md(f"""
## 6. Conclusion — GAN

* The DCGAN produces images that share the palette and coarse composition of the abstract art
  dataset, but they are blurrier and less textured than real paintings.
* Adversarial training is unstable by nature: the curves oscillate, and neither loss alone tells us
  whether the generator improved. Monitoring fixed-noise samples was the most useful diagnostic.
* A small GAN on CPU with {n_epochs} epochs and {size}×{size} images can capture global colours and
  blobs, not fine brush strokes. More epochs, higher resolution and more compute would be needed for
  higher fidelity.
* There is no KL divergence in this model: the GAN implicitly minimizes Jensen–Shannon divergence,
  while the VAE of Part 1 explicitly minimizes a KL term plus reconstruction.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.write(nb, NB / "part2_gan_abstract_art.ipynb")


if __name__ == "__main__":
    part1()
    part2()
    print("notebooks written")
