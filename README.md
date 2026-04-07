# Compressive Sensing Based Audio Signal Compression

A Python implementation of compressive sensing for audio signal compression using DCT sparsity and l1-minimization (Basis Pursuit) recovery. Based on the algorithm proposed by Jayarani et al. (2025).

## Overview

Traditional audio compression relies on Nyquist sampling followed by secondary codecs (MP3, AAC). Compressive Sensing (CS) offers an alternative: if a signal is sparse in some transform domain, it can be recovered from far fewer measurements than Nyquist requires. This shifts computational burden from the encoder to the decoder.

This project implements the CS pipeline for audio:
1. Segment audio into frames of N=256 samples
2. Transform to DCT domain (where audio is naturally sparse)
3. Compress using a Gaussian random sensing matrix (m x N, m << N)
4. Recover via l1-minimization (Basis Pursuit) using CVXPY/SCS
5. Reconstruct time-domain audio via inverse DCT

## Project Structure

```
compressive-sensing-audio/
|-- data/                  # Input WAV audio files
|-- output/                # Recovered audio, plots, benchmark CSV
|-- src/
|   |-- codec.py           # CompressiveSensingCodec class
|   |-- utils.py            # Audio I/O and metrics (SNR, CR)
|   +-- visualization.py   # Plotting functions (waveforms, analysis)
|-- main.py                # CLI entry point
+-- requirements.txt       # Dependencies
```

## Installation

```bash
git clone https://github.com/RushilJ2603/compressive-sensing-audio.git
cd compressive-sensing-audio
pip install -r requirements.txt
```

### Dependencies

- numpy
- scipy
- cvxpy
- matplotlib
- pandas
- tqdm

## Usage

### Single File Processing

```bash
python main.py --mode single --file data/piano.wav --m 64
```

### Benchmark Sweep

Runs all WAV files in `data/` with m = {32, 64, 86}:

```bash
python main.py --mode benchmark
```

### Analysis Plots

Generates additional analysis plots (DCT sparsity, error signal, frequency spectrum, SNR vs CR curve, zoomed waveforms, data reduction chart). Requires benchmark to have been run first:

```bash
python main.py --mode analysis
```

If benchmark data does not exist, it will be generated automatically.

## Theoretical Background

### Sparsity and DCT

Audio signals are approximately K-sparse in the DCT domain, meaning only K out of N coefficients carry significant energy. The sparse transform is:

```
a = B * A    where A in R^(Nx1), B in R^(NxN), a in R^(Nx1)
```

### Compression

A sensing matrix Psi (m x N, m << N) projects the sparse representation to a compressed measurement vector:

```
A_comp = Psi * a    where Psi in R^(mxN), A_comp in R^(mx1)
```

Gaussian random matrices normalized by 1/sqrt(m) satisfy the Restricted Isometry Property (RIP) with high probability, guaranteeing stable recovery.

### Recovery (Basis Pursuit)

Recovery solves the l1-minimization problem:

```
minimize  ||x||_1
subject to  Psi * x = A_comp
```

This is a convex relaxation of the NP-hard l0-minimization problem. Under RIP, both yield the same solution.

### Performance Metrics

- **SNR** = 10 * log10(sum(Ap^2) / sum((Ap - Ar)^2)) dB
- **Compression Ratio** = N / m

## Results

Tested on piano and jazz drum recordings with N=256 and m = {32, 64, 86}:

| Audio File     | m  | Compression Ratio | SNR (dB) |
|----------------|-----|-------------------|----------|
| jazz drum.wav  | 32  | 8.00 : 1          | 8.95     |
| jazz drum.wav  | 64  | 4.00 : 1          | 10.96    |
| jazz drum.wav  | 86  | 2.98 : 1          | 12.78    |
| piano.wav      | 32  | 8.00 : 1          | 4.11     |
| piano.wav      | 64  | 4.00 : 1          | 11.09    |
| piano.wav      | 86  | 2.98 : 1          | 18.34    |

### Key Findings

- SNR improves monotonically with m for both signals, confirming CS theory.
- Tonal signals (piano) achieve significantly better reconstruction than broadband signals (jazz drum) due to higher DCT sparsity.
- CR=4:1 (m=64) provides a practical balance between compression and quality (SNR > 10 dB).
- These results are consistent with the reference paper's findings using DFT and Haar transforms.

### Output Plots

The project generates the following visualizations:

**Benchmark plots** (via `--mode benchmark`):
- Waveform comparisons (original vs recovered) for each file and m value
- SNR comparison bar chart

**Analysis plots** (via `--mode analysis`):
- DCT sparsity analysis (time-domain frame vs DCT coefficients)
- DCT coefficient decay curve (log scale)
- Reconstruction error signal at each m
- FFT frequency spectrum comparison
- SNR vs compression ratio trade-off curve
- Data reduction percentage chart
- Zoomed-in waveform comparison

## References

[1] Electa Alice Jayarani A, Helen K Joy, Thenmozhi S. "Compressive Sensing Based Compression Algorithm for the Audio Signal", *Journal of Information Hiding and Multimedia Signal Processing*, Vol 16, No 1, March 2025.

[2] E. J. Candes, J. Romberg, T. Tao. "Robust uncertainty principles: exact signal reconstruction from highly incomplete frequency information", *IEEE Transactions on Information Theory*, 52(2), pp. 489-509, 2006.

[3] D. L. Donoho. "Compressed sensing", *IEEE Transactions on Information Theory*, 52(4), pp. 1289-1306, 2006.

[4] S. S. Chen, D. L. Donoho, M. A. Saunders. "Atomic Decomposition by Basis Pursuit", *SIAM Review*, 43(1), pp. 129-159, 2001.

[5] CVXPY - https://www.cvxpy.org/

[6] B. O'Donoghue et al. "Conic Optimization via Operator Splitting and Homogeneous Self-Dual Embedding", *Journal of Optimization Theory and Applications*, 2016.
