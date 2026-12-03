# Generative Face Synthesis 🎭
### An in-depth exploration of conditional generative models on the CelebA dataset

This project focuses on synthesizing face images with state-of-the-art architectures. Developed as a university project, it compares three fundamental approaches to generative AI: **CVAE**, **ACGAN** and **DDPM**, all implemented to generate human faces conditioned on specific attributes (*Male, Smiling, Young*).

---

## 🚀 Project Overview

The goal is controlled generation of 64x64-pixel images. Each model tackles the problem from a different angle:
- **CVAE**: learns a latent distribution and performs probabilistic reconstruction.
- **ACGAN**: adversarial training with an auxiliary classifier to keep attributes consistent.
- **DDPM**: iterative denoising with diffusion models.

---

## 🛠️ Installation and Usage

### Requirements
- Python 3.8+
- PyTorch (CUDA/MPS support recommended)
- Torchvision, Matplotlib, PIL, NumPy

### Running
1. Clone the repository:
   ```bash
   git clone https://github.com/Maurizio1202/Generative_AI_Project.git
   cd Generative_AI_Project
   ```
2. Train a model (e.g. ACGAN):
   ```bash
   cd ACGAN
   python main.py
   ```
3. Generate samples from a pretrained checkpoint:
   ```bash
   python generate.py
   ```

---

## 🧠 Implemented Models

### 1. Conditional Variational Autoencoder (CVAE)
A VAE variant that conditions both the encoder and the decoder on the target attributes.
- **Architecture**: convolutional blocks, with *ConvTranspose* layers for upsampling.
- **Conditioning**: attributes are concatenated both in the latent space and in the intermediate feature maps to maximize their influence.
- **Loss function**: maximizes the ELBO (Evidence Lower Bound), balancing *reconstruction loss* and *KL divergence*.

### 2. Auxiliary Classifier GAN (ACGAN)
A GAN extension that adds an auxiliary classifier to the discriminator.
- **Stability and control**: **Spectral Normalization** and **Gradient Penalty (WGAN-GP)** prevent mode collapse and keep training stable.
- **Discriminator**: besides telling real from fake, it predicts the image attributes, forcing the generator to produce faces consistent with the labels.
- **Components**: Global Average Pooling (GAP) and upsampling blocks with *nearest interpolation* to avoid checkerboard artifacts.

### 3. Denoising Diffusion Probabilistic Model (DDPM)
The most modern and best-performing model of the three, based on reverse diffusion.
- **U-Net with attention**: a deep architecture with *self-attention* and *residual blocks*.
- **AdaGN (Adaptive Group Normalization)**: time and condition signals are injected through adaptive normalization, letting the model scale and shift feature maps dynamically.
- **Advanced sampling**: support for **DDIM** (Denoising Diffusion Implicit Models) for faster generation and **Classifier-Free Guidance** for stronger attribute control.

---

## 📊 Dataset: CelebA
The project uses the **CelebA (Large-scale CelebFaces Attributes)** dataset.
- **Image size**: resized to 64x64 pixels.
- **Target attributes**:
  - `Male`
  - `Smiling`
  - `Young`

Attributes can be combined, for example to generate the face of a "young, smiling man" with high fidelity.

---

## 🛠️ Tech Stack
- **Framework**: PyTorch
- **Compute**: CUDA, MPS (Metal Performance Shaders) and CPU support.
- **Visualization**: Matplotlib, PIL.
- **Logging**: automatic checkpointing to resume training.

---

## 📂 Repository Structure
```text
├── ACGAN/   # GAN implementation (Generator, Discriminator, WGAN-GP)
├── CVAE/    # Conditional VAE implementation
├── DDPM/    # Diffusion model implementation (U-Net, AdaGN, DDIM)
└── ...
```
Each folder is self-contained, with its own `main.py` for training and `generate.py` for inference.

---

## 📈 Results and Conclusions
The models show a clear progression in quality:
1. **CVAE** produces slightly blurry images but with a well-structured latent space.
2. **ACGAN** delivers sharper images and precise attribute control.
3. **DDPM** achieves the most photorealistic results, capturing textures and fine details that the other approaches struggle to reproduce.
