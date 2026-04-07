import argparse
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.signal import chirp
from src.utils import load_audio, save_audio, calculate_snr, calculate_cr
from src.codec import CompressiveSensingCodec
from src.visualization import plot_waveforms, plot_benchmark_results, run_analysis

def process_single_file(filepath, m, N=256):
    """Process a single audio file: compress and recover using CS."""
    print(f"\n--- Processing: {os.path.basename(filepath)} ---")
    sr, original_signal = load_audio(filepath)

    codec = CompressiveSensingCodec(N=N, m=m)
    num_frames = int(np.ceil(len(original_signal) / N))
    recovered_signal = np.zeros(num_frames * N)
    padded_original = np.pad(original_signal, (0, (num_frames * N) - len(original_signal)), 'constant')

    print(f"Compressing and Recovering ({num_frames} frames)...")
    for i in tqdm(range(num_frames), desc="Processing Frames"):
        start, end = i * N, (i + 1) * N
        frame = padded_original[start:end]
        compressed = codec.compress(frame)
        recovered_frame = codec.recover(compressed)
        recovered_signal[start:end] = recovered_frame

    recovered_signal = recovered_signal[:len(original_signal)]

    snr = calculate_snr(original_signal, recovered_signal)
    cr = calculate_cr(N, m)
    print(f"\nResults -> SNR: {snr:.2f} dB | Compression Ratio: {cr:.2f}:1")

    base_name = os.path.splitext(os.path.basename(filepath))[0]
    out_wav = f"output/{base_name}_m{m}_recovered.wav"
    out_plot = f"output/{base_name}_m{m}_plot.png"

    save_audio(out_wav, sr, recovered_signal)
    plot_waveforms(original_signal, recovered_signal, f"{base_name} (m={m}, SNR={snr:.2f}dB)", out_plot)
    print(f"Saved outputs to /output directory.")
    return snr

def run_benchmark_sweep(data_dir, N=256):
    """Run a sweep over multiple audio files and m values."""
    print("\n--- Running Automated Benchmark Sweep ---")
    m_values = [32, 64, 86]
    results = []

    files = [f for f in os.listdir(data_dir) if f.endswith('.wav')]

    if not files:
        print("No .wav files found. Generating test files automatically...")
        t = np.linspace(0, 1, 8000)
        tone = np.sin(2 * np.pi * 440 * t)
        save_audio(os.path.join(data_dir, 'auto_test_tone.wav'), 8000, tone)
        sweep = chirp(t, f0=100, f1=2000, t1=1, method='linear')
        save_audio(os.path.join(data_dir, 'auto_test_sweep.wav'), 8000, sweep)
        files = [f for f in os.listdir(data_dir) if f.endswith('.wav')]

    for file in files:
        filepath = os.path.join(data_dir, file)
        for m in m_values:
            snr = process_single_file(filepath, m, N)
            results.append({
                "File": file,
                "Measurements (m)": m,
                "Compression Ratio": calculate_cr(N, m),
                "SNR (dB)": snr
            })

    df = pd.DataFrame(results)
    csv_path = "output/benchmark_report.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nBenchmark complete. Data saved to {csv_path}")
    plot_benchmark_results(csv_path, "output/benchmark_bar_chart.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compressive Sensing Audio Codec")
    parser.add_argument('--mode', type=str, choices=['single', 'benchmark', 'analysis'], default='single',
                        help='Run single file, benchmark sweep, or analysis plots.')
    parser.add_argument('--file', type=str, default='data/test.wav', help='Path to audio file (single mode)')
    parser.add_argument('--m', type=int, default=64, help='Measurement parameter (single mode)')

    args = parser.parse_args()
    os.makedirs('output', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    if args.mode == 'single':
        if not os.path.exists(args.file):
            print(f"Creating a test tone at {args.file} since it doesn't exist...")
            t = np.linspace(0, 1, 8000)
            test_tone = np.sin(2 * np.pi * 440 * t)
            save_audio(args.file, 8000, test_tone)
        process_single_file(args.file, args.m)
    elif args.mode == 'benchmark':
        run_benchmark_sweep('data')
    elif args.mode == 'analysis':
        csv = 'output/benchmark_report.csv'
        if not os.path.exists(csv):
            print("Benchmark data not found. Running benchmark first...")
            run_benchmark_sweep('data')
        run_analysis('data', 'output', csv)