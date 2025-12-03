# DPA for Molecular IR Spectroscopy

## Project Overview

This project applies **Deep Probabilistic Autoencoder (DPA)** to molecular infrared (IR) spectroscopy data for unsupervised learning of molecular structure-property relationships. The DPA model learns hierarchical latent representations of IR spectra and enables reconstruction, generation, and analysis of molecular vibrational signatures.

### Key Features
- **Hierarchical latent space learning** from IR spectra
- **Multi-scale compression** analysis (up to 666x compression)
- **Energy-based reconstruction quality** metrics
- **Molecular property correlation** in latent space
- **Visualization and analysis** tools for chemical interpretation

---

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (optional but recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/paraspb/Stats507.git
cd Stats507/Final_Project
```

### Step 2: Install All Dependencies

Install the project with all required dependencies using `pyproject.toml`:

```bash
pip install -e .
```

This will automatically install:
- **Core libraries**: numpy, pandas, torch, scikit-learn
- **Visualization**: matplotlib, seaborn
- **Analysis tools**: umap-learn, rdkit
- **DPA package**: DistributionalPrincipalAutoencoder
- **Utilities**: tqdm, jupyter

### Step 3: Verify Installation

```bash
python -c "import torch; import numpy; import pandas; from dpa.dpa_fit import DPA; print('✓ All packages installed successfully!')"
```

### GPU Support (Optional)

For CUDA-enabled GPU acceleration, install PyTorch with CUDA support:

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Check PyTorch installation and GPU availability:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Usage

### 1. Train the DPA Model

Train a new DPA model on IR spectra from a molecular database:

```bash
python train_dpa.py
```

**Key Configuration Parameters** (edit in `train_dpa.py`):
- `db_path`: Path to SQLite database with molecular data
- `n_samples`: Number of molecules to load (default: 80,000)
- `freq_range`: IR frequency range in cm⁻¹ (default: 0-4000)
- `num_epochs`: Training epochs (default: 1000)
- `batch_size`: Training batch size (default: 300)
- `hidden_dim`: Neural network hidden dimension (default: 512)

**Training Outputs**:
- `dpa_results/dpa_model.pth`: PyTorch model checkpoint
- `dpa_results/dpa_model_complete.pkl`: Complete model with scaler
- `dpa_results/latent_space.png`: 2D latent space visualization
- `dpa_results/reconstruction_examples.png`: Sample reconstructions

### 2. Analyze Results

Open the Jupyter notebook for interactive analysis:

```bash
jupyter notebook final_project.ipynb
```

**Analysis Features**:
1. Load and evaluate trained DPA model
2. Reconstruction quality analysis across latent dimensions
3. Energy loss and MSE metrics
4. Latent space visualization and clustering
5. Molecular property correlations (Band gap, HOMO, LUMO)
6. Functional group pattern identification

---

## Model Architecture

### DPA (Distributional Probabilistic Autoencoder)

The DPA uses a hierarchical latent variable model with:
- **Input**: IR spectra (2000 frequency points)
- **Latent hierarchy**: [1000, 500, 250, 125, 62, 31, 15, 7, 3] dimensions
- **Encoder**: Multi-layer neural network mapping spectra → latent codes
- **Decoder**: Multi-layer neural network mapping latent codes → spectra
- **Loss**: Energy distance (Cramér distance) between distributions

### Energy Score

The model uses **energy loss** as the primary metric:

```
Energy Loss = s1 - s2
```

Where:
- **s1** = E[d(X, G₁)] - Expected distance between real and generated samples
- **s2** = E[d(G₁, G₂)] - Expected distance between two generated samples

**Lower energy loss** indicates better reconstruction quality and diversity.

---

## Project Structure

```
Final_Project/
├── train_dpa.py              # Training script for DPA model
├── final_project.ipynb        # Analysis and visualization notebook
├── pyproject.toml             # Project dependencies and configuration
├── README.md                  # This file
├── dpa_results_80K/           # Trained model checkpoints (generated)
└── final_results/             # Analysis outputs (generated)
```

---

## Data Format

The training script expects a SQLite database with molecular spectral data:

**Database Schema**:
```sql
CREATE TABLE molecule (
    id INTEGER PRIMARY KEY,
    SMILES TEXT,
    Eg REAL,          -- Band gap (eV)
    Homo REAL,        -- HOMO energy (eV)
    Lumo REAL,        -- LUMO energy (eV)
    blob_data BLOB    -- Compressed spectral data (zlib + JSON)
);
```

**BLOB Format**: The `blob_data` contains zlib-compressed JSON:
```json
{
  "freq": [frequencies in cm⁻¹],
  "IR Inten": [IR intensities]
}
```

---

## Key Results

- **Best reconstruction**: Latent dimension 1000 (2x compression)
- **Optimal balance**: ~62D latent space (32x compression)
- **Latent space properties**: Molecular properties (Eg, HOMO, LUMO) correlate with latent codes
- **Chemical clustering**: Functional groups cluster in learned representations

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{dpa_ir_spectroscopy,
  title={Deep Probabilistic Autoencoder for Molecular IR Spectroscopy},
  author={Your Name},
  year={2025},
  institution={University of Michigan}
}
```

---

## License

This project is licensed under the MIT License.

---

## Troubleshooting

### Common Issues

**1. Import Error: Cannot find 'dpa' module**
```bash
# Make sure you installed with pip install -e .
# The DPA package will be installed automatically from GitHub
```

**2. CUDA Out of Memory**
```python
# Reduce batch_size in train_dpa.py
CONFIG['batch_size'] = 100  # or smaller
```

**3. Database Not Found**
```python
# Update db_path in train_dpa.py to your database location
CONFIG['db_path'] = 'path/to/your/database.db'
```

**4. RDKit Installation Issues**
```bash
# If RDKit fails, install via conda:
conda install -c conda-forge rdkit
```

---

## Contact

**Author**: Paras P Boruah  
**Email**: paraspb@umich.edu  
**GitHub**: https://github.com/paraspb/Stats507

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{dpa_ir_spectroscopy_2025,
  title={Deep Probabilistic Autoencoder for Molecular IR Spectroscopy},
  author={Boruah, Paras P},
  year={2025},
  institution={University of Michigan},
  url={https://github.com/paraspb/Stats507}
}
```

---

## Acknowledgments

- DPA implementation: DistributionalPrincipalAutoencoder package
- Molecular database: ChEMBL
- Course: STATS 507, University of Michigan
