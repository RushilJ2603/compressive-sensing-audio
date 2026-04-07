import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy import fft


def _load_wav(path):
    """Load WAV, convert to mono, normalize."""
    sr, d = wavfile.read(path)
    if len(d.shape) > 1:
        d = d.mean(axis=1)
    return sr, d / np.max(np.abs(d))


def plot_waveforms(original, recovered, title, save_path):
    """Plot original vs recovered waveform overlay."""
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
    """Bar chart comparing SNR across m values."""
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


def plot_dct_sparsity(data_dir, output_dir, audio_file="piano.wav", N=256):
    """DCT sparsity analysis: time-domain frame vs DCT coefficients."""
    _, signal = _load_wav(os.path.join(data_dir, audio_file))
    frame = signal[:N]
    dct_coeffs = fft.dct(frame, norm='ortho')

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    fig.suptitle(f"DCT Domain Sparsity Analysis ({audio_file}, N={N})", fontsize=13, fontweight='bold')

    axes[0].plot(frame, color='#1f77b4', linewidth=1.2)
    axes[0].set_title("Time Domain Frame")
    axes[0].set_xlabel("Sample Index")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    axes[1].stem(np.abs(dct_coeffs), linefmt='#ff7f0e', markerfmt='o', basefmt='gray')
    axes[1].set_title("DCT Coefficients (Magnitude)")
    axes[1].set_xlabel("DCT Index k")
    axes[1].set_ylabel("|X[k]|")
    axes[1].grid(True, alpha=0.3)

    threshold = 0.05 * np.max(np.abs(dct_coeffs))
    k_sig = np.sum(np.abs(dct_coeffs) > threshold)
    axes[1].axhline(y=threshold, color='red', linestyle='--', linewidth=1,
                    label=f'5% threshold ({k_sig} significant)')
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dct_sparsity_analysis.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [1/7] DCT sparsity analysis saved.")


def plot_dct_decay(data_dir, output_dir, audio_file="piano.wav", N=256):
    """Sorted DCT magnitudes (log scale) showing sparsity decay."""
    _, signal = _load_wav(os.path.join(data_dir, audio_file))
    dct_coeffs = fft.dct(signal[:N], norm='ortho')
    sorted_coeffs = np.sort(np.abs(dct_coeffs))[::-1]
    threshold = 0.05 * np.max(np.abs(dct_coeffs))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(sorted_coeffs, color='#2ca02c', linewidth=1.5)
    ax.set_title("Sorted DCT Coefficient Magnitudes (Log Scale)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Coefficient Rank")
    ax.set_ylabel("|X[k]| (log scale)")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=threshold, color='red', linestyle='--', linewidth=1, label='5% threshold')
    ax.fill_between(range(len(sorted_coeffs)), sorted_coeffs, alpha=0.15, color='#2ca02c')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dct_decay_curve.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [2/7] DCT decay curve saved.")


def plot_error_signal(data_dir, output_dir, audio_file="piano.wav", m_values=None, snr_values=None):
    """Reconstruction error signal (original - recovered) at each m."""
    m_values = m_values or [32, 64, 86]
    snr_values = snr_values or [4.11, 11.09, 18.34]
    _, original = _load_wav(os.path.join(data_dir, audio_file))
    base = os.path.splitext(audio_file)[0]

    recovered = []
    for m in m_values:
        _, rec = _load_wav(os.path.join(output_dir, f"{base}_m{m}_recovered.wav"))
        recovered.append(rec)

    L = min(len(original), *[len(r) for r in recovered])
    orig = original[:L]
    colors = ['#d62728', '#ff7f0e', '#2ca02c']

    fig, axes = plt.subplots(len(m_values), 1, figsize=(13, 7), sharex=True)
    fig.suptitle(f"Reconstruction Error ({base})", fontsize=13, fontweight='bold')

    for ax, rec, m, snr, color in zip(axes, recovered, m_values, snr_values, colors):
        ax.plot(orig - rec[:L], color=color, linewidth=0.4, alpha=0.8)
        ax.set_ylabel("Error")
        ax.set_title(f"m = {m}  (SNR = {snr} dB)", fontsize=10, loc='left')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-1, 1)

    axes[-1].set_xlabel("Sample Index")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"error_signal_{base}.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [3/7] Error signal plot saved.")


def plot_frequency_spectrum(data_dir, output_dir, audio_file="piano.wav",
                            m_values=None, snr_values=None):
    """FFT spectrum comparison: original vs recovered at each m."""
    m_values = m_values or [32, 64, 86]
    snr_values = snr_values or [4.11, 11.09, 18.34]
    sr, original = _load_wav(os.path.join(data_dir, audio_file))
    base = os.path.splitext(audio_file)[0]

    recovered = []
    for m in m_values:
        _, rec = _load_wav(os.path.join(output_dir, f"{base}_m{m}_recovered.wav"))
        recovered.append(rec)

    N_fft = 4096
    freqs = np.fft.rfftfreq(N_fft, d=1.0 / sr)
    orig_fft = np.abs(np.fft.rfft(original[:N_fft]))
    colors = ['#d62728', '#ff7f0e', '#2ca02c']

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Frequency Spectrum Comparison ({base})", fontsize=13, fontweight='bold')

    axes[0, 0].plot(freqs, 20 * np.log10(orig_fft + 1e-10), color='#1f77b4', linewidth=0.7)
    axes[0, 0].set_title("Original Spectrum")
    axes[0, 0].set_ylabel("Magnitude (dB)")
    axes[0, 0].set_xlim(0, sr / 2)
    axes[0, 0].grid(True, alpha=0.3)

    for ax, rec, m, snr, color in zip(
        [axes[0, 1], axes[1, 0], axes[1, 1]], recovered, m_values, snr_values, colors
    ):
        rec_fft = np.abs(np.fft.rfft(rec[:N_fft]))
        ax.plot(freqs, 20 * np.log10(orig_fft + 1e-10), color='#1f77b4', linewidth=0.5, alpha=0.5, label='Original')
        ax.plot(freqs, 20 * np.log10(rec_fft + 1e-10), color=color, linewidth=0.5, alpha=0.8, label=f'Recovered m={m}')
        ax.set_title(f"m = {m}  (SNR = {snr} dB)")
        ax.set_xlim(0, sr / 2)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes[1]:
        ax.set_xlabel("Frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Magnitude (dB)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "frequency_spectrum_comparison.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [4/7] Frequency spectrum comparison saved.")


def plot_snr_vs_cr(output_dir, csv_path, N=256):
    """SNR vs Compression Ratio trade-off curve."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for label, group in df.groupby('File'):
        name = os.path.splitext(label)[0]
        cr = group['Compression Ratio'].values
        snr = group['SNR (dB)'].values
        m_vals = group['Measurements (m)'].values
        ax.plot(cr, snr, 'o-', linewidth=2, markersize=8, label=name)
        for m, c, s in zip(m_vals, cr, snr):
            ax.annotate(f'm={m}\n{s:.1f} dB', (c, s), textcoords="offset points", xytext=(10, 5), fontsize=8)

    ax.set_xlabel("Compression Ratio (N/m)")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("SNR vs Compression Ratio", fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    ax.axhline(y=10, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.text(3.5, 10.5, "Acceptable Quality Threshold (10 dB)", fontsize=8, color='gray')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "snr_vs_cr_curve.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [5/7] SNR vs CR curve saved.")


def plot_data_reduction(output_dir, N=256, m_values=None):
    """Data reduction percentage bar chart."""
    m_values = m_values or [32, 64, 86]
    cr_vals = [N / m for m in m_values]
    reduction_pct = [(1 - m / N) * 100 for m in m_values]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([f"m={m}\nCR={cr:.2f}:1" for m, cr in zip(m_values, cr_vals)],
                  reduction_pct, color=['#d62728', '#ff7f0e', '#2ca02c'],
                  edgecolor='white', linewidth=2, width=0.5)

    for bar, pct in zip(bars, reduction_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{pct:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=12)

    ax.set_ylabel("Data Reduction (%)")
    ax.set_title("Data Reduction at Each Compression Level", fontsize=13, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)

    ax2 = ax.twinx()
    ax2.set_ylabel("Samples per Frame", color='gray')
    ax2.bar([f"m={m}\nCR={cr:.2f}:1" for m, cr in zip(m_values, cr_vals)],
            m_values, color='gray', alpha=0.15, width=0.5)
    for i, m in enumerate(m_values):
        ax2.text(i, m + 3, f"{m} / {N}", ha='center', fontsize=9, color='gray')
    ax2.set_ylim(0, N + 30)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "data_reduction_chart.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [6/7] Data reduction chart saved.")


def plot_zoomed_waveform(data_dir, output_dir, audio_file="piano.wav",
                         m_values=None, snr_values=None,
                         zoom_start=5000, zoom_end=5500):
    """Zoomed-in waveform comparison between original and recovered."""
    m_values = m_values or [32, 64, 86]
    snr_values = snr_values or [4.11, 11.09, 18.34]
    _, original = _load_wav(os.path.join(data_dir, audio_file))
    base = os.path.splitext(audio_file)[0]

    recovered = []
    for m in m_values:
        _, rec = _load_wav(os.path.join(output_dir, f"{base}_m{m}_recovered.wav"))
        recovered.append(rec)

    L = min(len(original), *[len(r) for r in recovered])
    orig = original[:L]
    t = np.arange(zoom_start, zoom_end)
    colors = ['#d62728', '#ff7f0e', '#2ca02c']

    fig, axes = plt.subplots(len(m_values), 1, figsize=(13, 7), sharex=True)
    fig.suptitle(f"Zoomed Waveform ({base}, Samples {zoom_start}-{zoom_end})", fontsize=13, fontweight='bold')

    for ax, rec, m, snr, color in zip(axes, recovered, m_values, snr_values, colors):
        ax.plot(t, orig[zoom_start:zoom_end], color='#1f77b4', linewidth=1.2, label='Original', alpha=0.9)
        ax.plot(t, rec[zoom_start:zoom_end], color=color, linewidth=1.2,
                label=f'Recovered (m={m})', alpha=0.8, linestyle='--')
        ax.set_ylabel("Amplitude")
        ax.set_title(f"m = {m}  (SNR = {snr} dB)", fontsize=10, loc='left')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Sample Index")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "zoomed_waveform_comparison.png"), dpi=200, bbox_inches='tight')
    plt.close()
    print("  [7/7] Zoomed waveform comparison saved.")


def run_analysis(data_dir, output_dir, csv_path, audio_file="piano.wav", N=256):
    """Generate all analysis plots. Requires benchmark outputs to exist."""
    print("\n--- Generating Analysis Plots ---")
    plot_dct_sparsity(data_dir, output_dir, audio_file, N)
    plot_dct_decay(data_dir, output_dir, audio_file, N)
    plot_error_signal(data_dir, output_dir, audio_file)
    plot_frequency_spectrum(data_dir, output_dir, audio_file)
    plot_snr_vs_cr(output_dir, csv_path, N)
    plot_data_reduction(output_dir, N)
    plot_zoomed_waveform(data_dir, output_dir, audio_file)
    print("\nAll analysis plots generated!")