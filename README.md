# Generative Face Synthesis 🎭
### Un'esplorazione avanzata di Modelli Generativi Condizionali sul dataset CelebA

Progetto dedicato alla sintesi di immagini facciali tramite architetture allo stato dell'arte. Il progetto, sviluppato in ambito accademico, mette a confronto tre approcci fondamentali dell'AI Generativa: **CVAE**, **ACGAN** e **DDPM**, tutti implementati per generare volti umani condizionati da attributi specifici (*Male, Smiling, Young*).

---

## 🚀 Panoramica del Progetto

L'obiettivo è la generazione controllata di immagini 64x64 pixel. Ogni modello affronta il problema da una prospettiva differente:
- **CVAE**: Apprendimento della distribuzione latente e ricostruzione probabilistica.
- **ACGAN**: Competizione tra avversari con classificazione ausiliaria per la coerenza degli attributi.
- **DDPM**: Processo iterativo di rimozione del rumore tramite modelli di diffusione.

---

## 🛠️ Installazione e Utilizzo

### Requisiti
- Python 3.8+
- PyTorch (con supporto CUDA/MPS consigliato)
- Torchvision, Matplotlib, PIL, NumPy

### Esecuzione
1. Clonare il repository:
   ```bash
   git clone https://github.com/tuo-username/Generative_AI_Project.git
   cd Generative_AI_Project
   ```
2. Per addestrare un modello (es. ACGAN):
   ```bash
   cd ACGAN
   python main.py
   ```
3. Per generare campioni utilizzando un checkpoint pre-addestrato:
   ```bash
   python generate.py
   ```

---

## 🧠 Modelli Implementati

### 1. Conditional Variational Autoencoder (CVAE)
Una variante del VAE che condiziona sia l'encoder che il decoder sugli attributi target.
- **Architettura**: Basata su blocchi convoluzionali e *ConvTranspose* per l'up-sampling.
- **Iniezione Condizionale**: Gli attributi vengono concatenati sia nello spazio latente che nelle feature map intermedie per massimizzare l'influenza del condizionamento.
- **Loss Function**: Massimizzazione della ELBO (Evidence Lower Bound), bilanciando *Reconstruction Loss* e *KL Divergence*.

### 2. Auxiliary Classifier GAN (ACGAN)
Un'estensione delle GAN che introduce un classificatore ausiliario nel discriminatore.
- **Stabilità e Controllo**: Utilizzo della **Spectral Normalization** e della **Gradient Penalty (WGAN-GP)** per prevenire il collasso del modo e garantire un training stabile.
- **Discriminatore**: Oltre a distinguere tra reale e falso, predice gli attributi dell'immagine, forzando il generatore a produrre volti coerenti con le label.
- **Componenti**: Global Average Pooling (GAP) e blocchi di up-sampling con *nearest interpolation* per evitare artefatti "checkerboard".

### 3. Denoising Diffusion Probabilistic Model (DDPM)
Il modello più moderno e performante della suite, basato sul concetto di diffusione inversa.
- **U-Net con Attention**: Architettura complessa dotata di *Self-Attention* e *Residual Blocks*.
- **AdaGN (Adaptive Group Normalization)**: Iniezione dei segnali di tempo e condizione tramite normalizzazione adattiva, permettendo al modello di scalare e traslare le feature map dinamicamente.
- **Campionamento Avanzato**: Supporto per **DDIM** (Denoising Diffusion Implicit Models) per una generazione più rapida e **Classifier-Free Guidance** per accentuare il controllo sugli attributi.

---

## 📊 Dataset: CelebA
Il progetto utilizza il dataset **CelebA (Large-scale CelebFaces Attributes)**.
- **Dimensioni Immagine**: Resize a 64x64 pixel.
- **Attributi Target**: 
  - `Male`
  - `Smiling`
  - `Young`
Il sistema permette di combinare questi attributi per generare, ad esempio, un volto di un "uomo, giovane e sorridente" con alta fedeltà.

---

## 🛠️ Stack Tecnologico
- **Framework**: PyTorch
- **Compute**: Supporto accelerazione CUDA, MPS (Metal Performance Shaders) e CPU.
- **Visualizzazione**: Matplotlib, PIL.
- **Logging**: Sistemi di checkpointing automatico per il ripristino del training.

---

## 📂 Struttura del Repository
```text
├── ACGAN/   # Implementazione GAN (Generator, Discriminator, WGAN-GP)
├── CVAE/    # Implementazione VAE Condizionale
├── DDPM/    # Implementazione Diffusion Model (U-Net, AdaGN, DDIM)
└── ...
```
Ogni directory è autocontenuta con il proprio script di `main.py` per il training e `generate.py` per l'inferenza.

---

## 📈 Risultati e Conclusioni
I modelli mostrano un'evoluzione chiara nella qualità:
1. **CVAE** produce immagini leggermente sfocate ma con uno spazio latente ben strutturato.
2. **ACGAN** offre una nitidezza superiore e un controllo netto sugli attributi.
3. **DDPM** raggiunge i risultati più fotorealistici, catturando texture e dettagli fini che gli altri approcci faticano a replicare.