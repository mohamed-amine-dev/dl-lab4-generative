# Lab 4 — Generative Models with PyTorch: AE, VAE and DCGAN

**Université Abdelmalek Essaadi — Faculté des Sciences et Techniques de Tanger**
**Département Génie Informatique — Master MBD — Deep Learning — Pr. ELAACHAK Lotfi**

**Objective:** get familiar with PyTorch by building and training three generative
architectures — an Auto-Encoder (AE), a Variational Auto-Encoder (VAE) on MNIST, and a
Deep Convolutional GAN (DCGAN) on abstract paintings — then evaluate them with loss curves,
reconstructions, latent-space plots and generated samples.

All numbers, figures and tables in this report come from **real runs executed on this
machine**. Notebooks are already executed and contain their outputs.

---

## 1. Datasets

| Part | Dataset | Link | Actually used |
|---|---|---|---|
| 1 | MNIST (official, 60 000 train / 10 000 test, 28×28 grayscale) | [kaggle.com/datasets/hojjatk/mnist-dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) | downloaded with `torchvision.datasets.MNIST` (same official IDX data), pixels in [0,1] |
| 2 | Abstract Art Gallery | [kaggle.com/datasets/bryanb/abstract-art-gallery](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery) | 2 808 usable images (one corrupt JPEG skipped), resized + center-cropped to **32×32**, normalized to [-1,1] |

The original paintings are 12-megapixel photos (e.g. 4000×3000). They are resized **once** into a
small `.npy` cache (`data/abstract_art_cache_32.npy`, gitignored) so that epochs do not re-decode
huge JPEGs.

---

## 2. Hardware really used

* **No NVIDIA GPU** on this machine (`nvidia-smi` not found), so **everything ran on CPU**.
  `torch.cuda.is_available()` is `False`; the notebooks print `device: cpu`.
* Python 3.13, PyTorch **2.15.0+cpu**, torchvision 0.29.2, Windows 10/11, 16 logical CPUs.
* `num_workers=0` in every DataLoader (Windows constraint).
* Training times (measured, final runs only):
  AE ≈ **10.7 min** (10 epochs), VAE ≈ **8.7 min** (10 epochs), DCGAN ≈ **11.6 min** (12 epochs).
  Hyper-parameter sweeps add ~3 min per model.
* Because of the CPU budget, the GAN uses **32×32** images and **12 epochs** instead of 64×64/40+
  epochs; this is stated explicitly wherever the results are discussed.

---

## 3. Part 1 — AE and VAE on MNIST

### 3.1 Architectures

Both models are fully connected and use a **2-dimensional latent space** so that the latent space can
be plotted directly (no PCA/t-SNE needed). Decoders end with a sigmoid, outputs in [0,1].

* **AE:** encoder `784 → 256 → 64 → 2` (ReLU), decoder `2 → 64 → 256 → 784` (ReLU + sigmoid).
  Loss: MSE. Optimizer: Adam.
* **VAE:** encoder trunk `784 → 256 → 64`, two heads `mu` and `logvar` (dim 2);
  reparameterization `z = mu + eps · exp(logvar/2)`; decoder `2 → 64 → 256 → 784`.
  Loss = `BCE(reconstruction, reduction="sum") + KL(q(z|x) || N(0,I))`.

Code: [`src/models.py`](src/models.py), training: [`src/train_ae.py`](src/train_ae.py),
[`src/train_vae.py`](src/train_vae.py).

### 3.2 Small hyper-parameter comparison

Sweep: batch size 128, Adam, **4 epochs**, on a **10 000-image training subset** (a full sweep would
be too slow on CPU), evaluated on the full MNIST test set. Final models are then retrained on all
60 000 images.

**AE — test MSE per pixel**

| learning rate | latent dim | epochs | test MSE / pixel |
|---|---|---|---|
| **1e-3** | **2** | 4 | **0.05384** |
| 5e-4 | 2 | 4 | 0.05594 |
| 1e-3 | 8 | 4 | 0.03696 |

**VAE — test losses per image** (BCE summed over 784 pixels + KL)

| learning rate | latent dim | epochs | total | reconstruction | KL | KL share |
|---|---|---|---|---|---|---|
| **1e-3** | **2** | 4 | **174.3** | 169.9 | 4.4 | 2.6% |
| 5e-4 | 2 | 4 | 186.4 | 183.0 | 3.3 | 1.8% |
| 1e-3 | 8 | 4 | 166.2 | 157.6 | 8.7 | 5.5% |

**Chosen:** lr = 1e-3 for both; latent dim 2 for both final models. Latent 8 reconstructs better,
but latent 2 makes the latent-space figure direct and interpretable, and the gap closes with longer
training (AE reaches 0.04000 at 10 epochs).

### 3.3 Final training and loss curves

AE: 10 epochs, Adam lr=1e-3, batch 128 → **test MSE 0.04000 per pixel**.
VAE: 10 epochs, same settings → **test total 149.0 per image** (reconstruction **143.0**,
KL **6.03**, i.e. KL ≈ 4.2% of the reconstruction term), **test MSE 0.04064 per pixel**.
The two reconstruction errors are therefore almost identical.

![AE loss](figures/ae_loss.png)

![VAE loss (total, reconstruction, KL)](figures/vae_loss.png)

The AE loss decreases quickly and plateaus. For the VAE, reconstruction and KL both decrease and the
KL settles around 6 instead of collapsing to 0 — the posterior stays close to the prior without
destroying reconstruction.

### 3.4 Reconstructions

![AE reconstructions](figures/ae_reconstructions.png)

![VAE reconstructions](figures/vae_reconstructions.png)

Both models recover digit shapes and stroke thickness, but the outputs are smoother than the
originals. On the 8 displayed test images the mean absolute Laplacian (sharpness proxy) is 0.421 for
the originals vs 0.249 (AE) and 0.256 (VAE), with MSE 0.033 (AE) vs 0.036 (VAE): the two models are
very close on reconstruction.

### 3.5 Latent space of the test set

![AE latent space](figures/ae_latent.png)

![VAE latent space](figures/vae_latent.png)

Measured on the full test set:

* AE codes: mean **(2.68, 4.13)**, std **(5.57, 4.33)**, range **[-18.7, 24.9] × [-11.6, 23.7]**.
* VAE codes (`mu`): mean **(0.12, 0.01)**, std **(1.10, 1.18)**, range **[-4.4, 3.8] × [-3.2, 3.7]**.
* 2D silhouette score of digit labels (3 000-point subsample): **AE 0.028 vs VAE 0.086**.

The AE code is not centred and the classes overlap strongly in 2D. The VAE code is compact,
centred on the prior and better separated. The KL term is what forces this structure —
and it is what makes sampling from `N(0,I)` meaningful.

### 3.6 Generating digits with the VAE

![VAE samples from the prior](figures/vae_samples.png)

![VAE 2D latent grid walk](figures/vae_latent_grid.png)

Left: 64 samples drawn from `z ~ N(0,I)` and decoded — readable digit-like shapes. Right: an 8×8
walk over the latent grid [-2,2]², where digits morph continuously from one shape to another,
showing that the decoder learned a smooth manifold rather than isolated codes.

### 3.7 Conclusion — AE vs VAE

* **Reconstruction:** essentially on par (0.04000 vs 0.04064 MSE/pixel); both are slightly smoother
  than the originals.
* **Latent structure:** the AE latent space is irregular, off-centre and weakly separated
  (silhouette 0.028); the VAE latent space is centred, compact and better separated (silhouette
  0.086) thanks to the KL term.
* **Generation:** only the VAE can generate new digits by sampling the prior; the AE can only
  reconstruct or decode points taken from its training codes.
* **Cost:** the VAE must balance reconstruction against KL, but it gains a usable generative model.
  This is the classic reconstruction-versus-regularisation trade-off.

---

## 4. Part 2 — DCGAN on the Abstract Art Gallery

### 4.1 Architecture and training setup

Every item asked in the announcement is an explicit section of [`src/train_gan.py`](src/train_gan.py):

| Item | Implementation |
|---|---|
| Generator | `z(100) → ConvTranspose 4×4 (256) → 128 → 64 → 32 → 3`, BatchNorm + ReLU, **Tanh** output (32×32) |
| Discriminator | `3 → 32 → 64 → 128 → 1 logit`, LeakyReLU(0.2) + BatchNorm, sigmoid at inference |
| Loss | `BCEWithLogitsLoss` (non-saturating generator objective) |
| Initialization | all conv/BN weights ~ **N(0, 0.02)**, biases 0 |
| Device | CUDA if available, otherwise CPU (**CPU here**) |
| DataLoader | 32×32 RGB, center crop, Normalize(0.5,0.5) → [-1,1], batch 64, `num_workers=0` |
| Optimizers | Adam, **lr = 2e-4, betas = (0.5, 0.999)** for both G and D |
| Training | 12 epochs, alternative D/G updates, fixed noise samples every 4 epochs |

> **Remark about the “KL divergence” in the announcement.** A standard GAN has **no KL term**: its
> minimax objective implicitly minimizes the **Jensen–Shannon divergence** between real and generated
> distributions. There is no honest KL curve to plot, so this report shows the generator and
> discriminator losses and the average `D(x)` / `D(G(z))` probabilities instead.

### 4.2 Loss curves

Final epoch: **D loss 0.763**, **G loss 1.922**, **D(x) 0.704**, **D(G(z)) 0.308**.

![GAN losses and D outputs](figures/gan_losses.png)

The losses oscillate rather than converge, which is normal for adversarial training: from epoch 5
the discriminator starts to win (`D(x) > 0.5`, `D(G(z)) < 0.3`) while the generator loss rises. Loss
values alone do not measure image quality — the sample grids below matter more.

![Generator progress with fixed noise](figures/gan_progress.png)

With the same fixed noise at epochs 4, 8 and 12, the generator moves from coarse colour blobs to
larger, more structured colour fields.

### 4.3 Generated vs real images

![Generated vs real](figures/gan_generated_vs_real.png)

![Generated samples](figures/gan_samples.png)

**Honest comparison.** The generated 32×32 images contain plausible large-scale colour fields and
gradients that match the dataset palette, but they are clearly softer and lack fine brush-stroke
texture. Objective proxies confirm this:

| statistic | generated | real |
|---|---|---|
| mean pixel value | 0.549 | 0.530 |
| std of pixel values | 0.240 | 0.279 |
| Laplacian sharpness | 0.392 | 0.545 |
| colourfulness | 0.171 | 0.157 |
| pairwise L1 diversity (32 images) | 0.194 | 0.320 |

Generated images are less varied than real ones (L1 diversity 0.194 vs 0.320), so there is some loss
of diversity, but not a complete mode collapse: the samples differ from each other. A small DCGAN
trained for 12 epochs on CPU at 32×32 can capture global colours and coarse composition, not detailed
paintings. More epochs, higher resolution and more compute would be needed for higher fidelity.

### 4.4 Conclusion — GAN

* The DCGAN produces images with the right palette and coarse structure, but they are blurrier and
  less diverse than the real paintings.
* Adversarial training is unstable: losses oscillate and neither curve alone indicates whether the
  generator improved. Fixed-noise sample grids were the most useful diagnostic.
* Unlike the VAE, the GAN has no explicit KL term (it targets Jensen–Shannon implicitly), and it
  cannot give a likelihood. Its strength is sharp-ish implicit generation; here, CPU limits kept the
  resolution and training budget small.

---

## 5. What I learned

I had already used neural networks for classification, but this lab made me build models that
*produce* data, which is a different mindset. The auto-encoder was the easiest: compress a digit to
two numbers and reconstruct it. Seeing the reconstruction grid made the idea concrete, and the loss
curve showed that most of the progress happens in the first epochs.

The VAE was the most interesting part. The reparameterization trick looked like a small detail in the
formula, but implementing `mu + eps * exp(logvar/2)` made it clear why it works: it keeps the
sampling operation differentiable, so backpropagation can still train the encoder. The KL term was
also clearer after seeing the latent plots: without it (AE) the codes are spread out and off-centre;
with it (VAE) they are compact around zero, and that is exactly why we can sample new digits. I also
learned that the KL weight is a real trade-off — too much and reconstructions get blurry, too little
and the latent space is no longer usable for generation.

The GAN felt the most unstable. With two networks learning against each other, the losses do not
behave like normal training curves: they oscillate, and a lower generator loss does not automatically
mean better images. Looking at fixed-noise samples every few epochs was much more informative than
the numbers. I also understood why the lab mentions KL divergence for the GAN even though a standard
GAN has none: it minimizes Jensen–Shannon divergence implicitly, while the VAE has an explicit KL
term. Finally, the CPU constraint was a practical lesson: I had to reduce image size to 32×32 and use
fewer epochs, and I learned to cache the resized dataset so that training does not spend its time
decoding 12-megapixel JPEGs. GPU memory/compute is not a detail for generative models — it directly
determines the resolution and quality you can reach.

---

## 6. How to run

### Windows PowerShell (what was actually used)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Data
python -m kaggle datasets download -d bryanb/abstract-art-gallery -p data/abstract_art --unzip

# Training (CPU settings; ~10 min per script on this machine)
python src\train_ae.py
python src\train_vae.py
python src\train_gan.py --size 32 --epochs 12 --sample-every 4

# Extra GAN quality metrics + comparison figure
python src\analyze_gan.py

# Rebuild and execute the notebooks
python src\make_notebooks.py
python -m nbconvert --to notebook --execute --inplace notebooks\part1_ae_vae_mnist.ipynb --ExecutePreprocessor.kernel_name=dl-lab4
python -m nbconvert --to notebook --execute --inplace notebooks\part2_gan_abstract_art.ipynb --ExecutePreprocessor.kernel_name=dl-lab4
```

### Linux / Colab / Kaggle

```bash
python -m pip install -r requirements.txt
python src/train_ae.py --epochs 20
python src/train_vae.py --epochs 20
python src/train_gan.py --size 64 --epochs 50      # GPU recommended
python src/make_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

The notebooks are self-contained for reading the results; their first cells download MNIST with
torchvision and (only if missing) the art dataset with `kagglehub`, then select CUDA when available.
The MNIST notebooks run in a few seconds; the GAN notebook only loads saved figures/arrays.

---

## 7. Repository structure

```
dl-lab4-generative/
├── Atelier4.pdf
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── part1_ae_vae_mnist.ipynb          # executed, outputs included
│   └── part2_gan_abstract_art.ipynb      # executed, outputs included
├── src/
│   ├── models.py                         # AE, VAE, DCGAN Generator/Discriminator
│   ├── common.py                         # seeds, device, MNIST loaders, IO
│   ├── train_ae.py                       # sweep + final AE training
│   ├── train_vae.py                      # sweep + final VAE training
│   ├── train_gan.py                      # DCGAN training (every announcement item commented)
│   ├── analyze_gan.py                    # sharpness/diversity metrics + comparison figure
│   └── make_notebooks.py                 # builds the notebooks from results/*.json
├── figures/                              # all plots and sample grids
└── results/                              # per-epoch metrics (JSON) + small arrays/checkpoints
```

`data/`, the virtual environment and large `*.pt` checkpoints are gitignored. The tiny saved `.npz`
arrays in `results/` are enough to rebuild every figure without retraining.
