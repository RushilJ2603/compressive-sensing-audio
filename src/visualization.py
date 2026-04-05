import matplotlib.pyplot as plt
import os
import pandas as pd

def plot_waveforms(original, recovered, title, save_path):
    """Generates the side-by-side waveform comparison (Figure 6 in paper)."""
    plt.figure(figsize=(12, 4))
    plt.plot(original, label='Primary Signal', color='#1f77b4', alpha=0.9, linewidth=0.8)
    plt.plot(recovered, label='Recovered Signal', color='#ff7f0e', alpha=0.7, linewidth=0.8)
    plt.title(title)
    plt.xlabel('Time (Samples)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_benchmark_results(csv_path, save_path):
    """Generates a bar chart comparing SNR across different m values (Figure 5)."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return
        
    df.pivot(index='File', columns='Measurements (m)', values='SNR (dB)').plot(
        kind='bar', figsize=(10, 6), colormap='viridis'
    )
    
    plt.title('SNR Comparison for Different Measurement Values (m)')
    plt.ylabel('SNR (dB)')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()