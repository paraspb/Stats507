#!/usr/bin/env python3
"""
DPA Training Script for IR Spectra
Train Distributional Principle Autoencoder on molecular IR spectroscopy data
"""

import sys
import os
import sqlite3
import json
import zlib
import pickle
from pathlib import Path

# Force unbuffered output for real-time logging in SLURM
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt

# Add parent directory to path for DPA module
sys.path.append("..")
from dpa.dpa_fit import DPA

# OpenMP compatibility fix
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

print("="*80, flush=True)
print("DPA TRAINING ON IR SPECTRA - SLURM VERSION", flush=True)
print("="*80, flush=True)

# Configuration
CONFIG = {
    'db_path': 'Raman-ChEMBL-part1.db',
    'n_samples': 80000,
    'freq_range': (0, 4000),
    'gamma': 10,
    'n_points': 2000,
    'test_size': 0.2,
    'random_state': 42,
    'batch_size': 300,
    'num_epochs': 1000,
    'lr': 0.0001,
    'hidden_dim': 512,
    'num_layer': 4,
    'print_every': 100,
    'save_dir': './dpa_results'
}

print("\nConfiguration:", flush=True)
for key, value in CONFIG.items():
    print(f"  {key}: {value}", flush=True)


# ============================================================================
# Helper Functions
# ============================================================================

def lorentzian(x, x0, gamma, intensity):
    """Lorentzian lineshape for spectral broadening."""
    return intensity * gamma**2 / ((x - x0)**2 + gamma**2)


def generate_spectrum(freq, intensities, freq_range=(0, 4000), n_points=2000, gamma=10):
    """
    Generate broadened spectrum from stick spectrum.
    
    Parameters:
    -----------
    freq : array
        Peak frequencies (cm⁻¹)
    intensities : array
        Peak intensities (IR intensities)
    freq_range : tuple
        (min_freq, max_freq) in cm⁻¹
    n_points : int
        Number of points in output spectrum
    gamma : float
        Lorentzian width parameter (cm⁻¹)
        
    Returns:
    --------
    freq_axis : array
        Frequency axis
    spectrum : array
        Broadened spectrum
    """
    freq_axis = np.linspace(freq_range[0], freq_range[1], n_points)
    spectrum = np.zeros(n_points)
    
    for f0, intensity in zip(freq, intensities):
        if freq_range[0] <= f0 <= freq_range[1] and intensity > 0:
            spectrum += lorentzian(freq_axis, f0, gamma, intensity)
    
    return freq_axis, spectrum


def load_ir_spectra(db_path, n_samples=1000, freq_range=(0, 4000), gamma=10):
    """
    Load and generate IR spectra for molecules from database.
    
    Returns:
    --------
    X_ir : ndarray, shape (n_samples, n_points)
        IR spectra matrix
    df_molecules : DataFrame
        Molecular properties
    valid_indices : list
        Indices of successfully processed molecules
    freq_axis : array
        Frequency axis for the spectra
    """
    print("\n" + "="*80, flush=True)
    print("LOADING DATA FROM DATABASE", flush=True)
    print("="*80, flush=True)
    
    # Connect to database
    conn = sqlite3.connect(db_path)
    
    # Load molecules
    df = pd.read_sql_query(f"""
        SELECT id, SMILES, Eg, Homo, Lumo, blob_data 
        FROM molecule 
        LIMIT {n_samples}
    """, conn)
    
    print(f"\nLoaded {len(df)} molecules from database", flush=True)
    print(f"Frequency range: {freq_range[0]}-{freq_range[1]} cm⁻¹", flush=True)
    
    X_ir = []
    valid_indices = []
    
    print("\nGenerating IR spectra...", flush=True)
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing molecules"):
        try:
            # Decompress BLOB: zlib → JSON (NOT pickle!)
            decompressed = zlib.decompress(row['blob_data'])
            spectral_dict = json.loads(decompressed)
            
            # Extract vibrational data - USE IR INTENSITIES
            freq = np.array(spectral_dict.get('freq', []))
            ir_inten = np.array(spectral_dict.get('IR Inten', []))
            
            if len(freq) > 0 and len(ir_inten) > 0:
                # Generate continuous spectrum
                freq_axis, spectrum = generate_spectrum(freq, ir_inten, 
                                                        freq_range=freq_range, 
                                                        gamma=gamma)
                X_ir.append(spectrum)
                valid_indices.append(idx)
            else:
                # Empty spectrum
                X_ir.append(np.zeros(1000))
        except Exception as e:
            # Failed to process - use zeros
            X_ir.append(np.zeros(1000))
    
    X_ir = np.array(X_ir)
    
    print(f"\n✓ Generated {len(valid_indices)}/{len(df)} valid IR spectra", flush=True)
    print(f"  Spectrum shape: {X_ir.shape}", flush=True)
    print(f"  Resolution: {(freq_range[1] - freq_range[0]) / 1000:.2f} cm⁻¹ per point", flush=True)
    
    conn.close()
    
    return X_ir, df, valid_indices, freq_axis


# ============================================================================
# Main Training Pipeline
# ============================================================================

def main():
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*80}", flush=True)
    print(f"DEVICE: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)
    print(f"{'='*80}", flush=True)
    
    # Load data
    X_ir, df_molecules, valid_idx, freq_axis = load_ir_spectra(
        CONFIG['db_path'],
        n_samples=CONFIG['n_samples'],
        freq_range=CONFIG['freq_range'],
        gamma=CONFIG['gamma']
    )
    
    # Filter to valid spectra
    X_ir_valid = X_ir[valid_idx]
    df_valid = df_molecules.iloc[valid_idx].reset_index(drop=True)
    
    print(f"\n✓ Final dataset: {X_ir_valid.shape}", flush=True)
    print(f"  {X_ir_valid.shape[0]} molecules × {X_ir_valid.shape[1]} frequency points", flush=True)
    
    # Normalize data
    print("\n" + "="*80, flush=True)
    print("NORMALIZING DATA", flush=True)
    print("="*80, flush=True)
    
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X_ir_valid)
    
    print(f"\nBefore normalization:", flush=True)
    print(f"  Mean: {X_ir_valid.mean():.6e}", flush=True)
    print(f"  Std:  {X_ir_valid.std():.6e}", flush=True)
    print(f"\nAfter normalization:", flush=True)
    print(f"  Mean: {X_normalized.mean():.6e}", flush=True)
    print(f"  Std:  {X_normalized.std():.6e}", flush=True)
    
    # Train/test split
    idx_train, idx_test = train_test_split(
        np.arange(len(X_normalized)),
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_state']
    )
    
    X_train = X_normalized[idx_train]
    X_test = X_normalized[idx_test]
    
    print(f"\n✓ Dataset split:")
    print(f"  Training set: {X_train.shape}")
    print(f"  Test set:     {X_test.shape}")
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    
    print(f"\n✓ Tensors created on {device}")
    
    # Setup DPA architecture
    print("\n" + "="*80)
    print("INITIALIZING DPA MODEL")
    print("="*80)
    
    input_dim = X_train.shape[1]
    
    # Create hierarchical latent dimensions
    latent_dims = []
    current_dim = input_dim // 2
    while current_dim >= 2:
        latent_dims.append(current_dim)
        current_dim = current_dim // 2
    latent_dims = latent_dims[:12]  # Limit depth
    
    print(f"\nDPA Architecture:")
    print(f"  Input dimension: {input_dim}")
    print(f"  Latent hierarchy: {latent_dims}")
    print(f"  Number of layers: {len(latent_dims)}")
    print(f"  Final compression: {input_dim}D → {latent_dims[-1]}D")
    
    # Initialize DPA
    dpa = DPA(
        data_dim=input_dim,
        latent_dims=latent_dims,
        num_layer=CONFIG['num_layer'],
        hidden_dim=CONFIG['hidden_dim'],
        noise_dim=100,
        linear=False,
        standardize=False,  # Already normalized!
        lr=CONFIG['lr'],
        beta=1.0,
        device=device
    )
    
    print(f"\n✓ DPA initialized!")
    print(f"  Network layers: {dpa.num_layer}")
    print(f"  Hidden units: {dpa.hidden_dim}")
    print(f"  Learning rate: {dpa.lr}")
    print(f"  Device: {dpa.device}")
    
    # Train model
    print("\n" + "="*80)
    print("TRAINING DPA")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Dataset: {X_train.shape[0]} train, {X_test.shape[0]} test")
    print(f"  Batch size: {CONFIG['batch_size']}")
    print(f"  Epochs: {CONFIG['num_epochs']}")
    print(f"  Device: {device}")
    print("\nStarting training...\n")
    
    # Create output directory
    os.makedirs(CONFIG['save_dir'], exist_ok=True)
    
    # Train
    history = dpa.train(
        x=X_train_tensor,
        x_te=X_test_tensor,
        num_epochs=CONFIG['num_epochs'],
        batch_size=CONFIG['batch_size'],
        print_every_nepoch=CONFIG['print_every'],
        save_dir=CONFIG['save_dir'],
        save_loss=True
    )
    
    print("\n" + "="*80, flush=True)
    print("✓ TRAINING COMPLETE!", flush=True)
    print("="*80, flush=True)
    
    # Evaluate reconstruction
    print("\n" + "="*80, flush=True)
    print("EVALUATING RECONSTRUCTION", flush=True)
    print("="*80, flush=True)
    
    # Use mean=True and gen_sample_size=1 to get shape (batch, features)
    X_reconstructed = dpa.reconstruct(X_test_tensor, mean=True, gen_sample_size=1).cpu().detach().numpy()
    mse = np.mean((X_test - X_reconstructed)**2, axis=1)
    
    print(f"\nReconstruction MSE:", flush=True)
    print(f"  Mean: {mse.mean():.6f}", flush=True)
    print(f"  Std:  {mse.std():.6f}", flush=True)
    print(f"  Min:  {mse.min():.6f}", flush=True)
    print(f"  Max:  {mse.max():.6f}", flush=True)
    
    # Save model checkpoint (PyTorch format)
    print("\n" + "="*80, flush=True)
    print("SAVING MODEL", flush=True)
    print("="*80, flush=True)
    
    model_path_pth = os.path.join(CONFIG['save_dir'], 'dpa_model.pth')
    torch.save({
        'model_state_dict': dpa.model.state_dict(),  # Use dpa.model, not dpa
        'config': CONFIG,
        'input_dim': input_dim,
        'latent_dims': latent_dims,
        'scaler': scaler,  # Save full scaler object
        'freq_axis': freq_axis,
        'train_indices': idx_train,
        'test_indices': idx_test,
        'df_valid': df_valid,  # Save dataframe for analysis
        'X_test': X_test,  # Save test spectra (normalized)
        'reconstruction_mse': {
            'mean': mse.mean(),
            'std': mse.std(),
            'min': mse.min(),
            'max': mse.max(),
            'per_sample': mse
        }
    }, model_path_pth)
    
    print(f"\n✓ PyTorch model saved to: {model_path_pth}", flush=True)
    print(f"  Model file size: {os.path.getsize(model_path_pth) / 1e6:.2f} MB", flush=True)
    
    # Save complete model as pickle file
    model_path_pkl = os.path.join(CONFIG['save_dir'], 'dpa_model_complete.pkl')
    model_data = {
        'dpa_model': dpa,
        'scaler': scaler,
        'config': CONFIG,
        'latent_dims': latent_dims,
        'freq_axis': freq_axis,
        'train_indices': idx_train,
        'test_indices': idx_test,
        'df_valid': df_valid,
        'reconstruction_mse': {
            'mean': mse.mean(),
            'std': mse.std(),
            'min': mse.min(),
            'max': mse.max(),
            'per_sample': mse
        }
    }
    
    with open(model_path_pkl, 'wb') as f:
        pickle.dump(model_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"✓ Complete model (pickle) saved to: {model_path_pkl}", flush=True)
    print(f"  Pickle file size: {os.path.getsize(model_path_pkl) / 1e6:.2f} MB", flush=True)
    
    # Generate latent space visualization
    print("\n" + "="*80, flush=True)
    print("GENERATING VISUALIZATIONS", flush=True)
    print("="*80, flush=True)
    
    # Encode to latent space
    Z_encoded = dpa.encode(X_test_tensor)
    
    print(f"\nEncoded representations:", flush=True)
    print(f"  Number of latent codes: {len(Z_encoded)}", flush=True)
    print(f"  Shape of first code: {Z_encoded[0].shape}", flush=True)
    
    # For visualization, use the first 2 dimensions of the first latent code
    Z_for_viz = Z_encoded[0].cpu().detach().numpy()
    
    # If latent dimension is 1D, we can't make a 2D plot
    if Z_for_viz.shape[1] >= 2:
        # Plot latent space using first 2 dimensions
        colors_eg = df_valid.iloc[idx_test]['Eg'].values
        colors_homo = df_valid.iloc[idx_test]['Homo'].values
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        scatter1 = axes[0].scatter(Z_for_viz[:, 0], Z_for_viz[:, 1], 
                                   c=colors_eg, cmap='viridis', 
                                   alpha=0.6, s=50)
        axes[0].set_xlabel('Latent Dimension 1', fontsize=12)
        axes[0].set_ylabel('Latent Dimension 2', fontsize=12)
        axes[0].set_title('DPA Latent Space (colored by Band Gap)', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        plt.colorbar(scatter1, ax=axes[0], label='Band Gap (eV)')
        
        scatter2 = axes[1].scatter(Z_for_viz[:, 0], Z_for_viz[:, 1], 
                                   c=colors_homo, cmap='plasma', 
                                   alpha=0.6, s=50)
        axes[1].set_xlabel('Latent Dimension 1', fontsize=12)
        axes[1].set_ylabel('Latent Dimension 2', fontsize=12)
        axes[1].set_title('DPA Latent Space (colored by HOMO)', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        plt.colorbar(scatter2, ax=axes[1], label='HOMO (eV)')
        
        plt.tight_layout()
        viz_path = os.path.join(CONFIG['save_dir'], 'latent_space.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Latent space visualization saved to: {viz_path}", flush=True)
    else:
        print(f"\n⚠ Latent dimension too small for 2D visualization (shape: {Z_for_viz.shape})", flush=True)
    
    # Plot reconstruction examples
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, ax in enumerate(axes):
        if i < len(X_test):
            ax.plot(freq_axis, X_test[i], 'b-', label='Original', alpha=0.7, linewidth=1.5)
            ax.plot(freq_axis, X_reconstructed[i], 'r--', label='Reconstructed', alpha=0.7, linewidth=1.5)
            ax.set_xlabel('Wavenumber (cm⁻¹)')
            ax.set_ylabel('Normalized Intensity')
            ax.set_title(f'Test Molecule {i+1} (MSE: {mse[i]:.6f})')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    recon_path = os.path.join(CONFIG['save_dir'], 'reconstruction_examples.png')
    plt.savefig(recon_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Reconstruction examples saved to: {recon_path}", flush=True)
    
    print("\n" + "="*80, flush=True)
    print("✓ ALL TASKS COMPLETE!", flush=True)
    print("="*80, flush=True)
    print(f"\nResults saved to: {CONFIG['save_dir']}/", flush=True)
    print(f"  - dpa_model.pth (PyTorch checkpoint)", flush=True)
    print(f"  - dpa_model_complete.pkl (Complete model with scaler)", flush=True)
    print(f"  - latent_space.png", flush=True)
    print(f"  - reconstruction_examples.png", flush=True)
    print(f"  - loss history files", flush=True)
    

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"ERROR: {e}")
        print(f"{'='*80}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
