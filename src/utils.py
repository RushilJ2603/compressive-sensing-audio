import numpy as np
from scipy.io import wavfile
import os

def load_audio(filepath):
    """Load WAV file, convert to mono, normalize to [-1, 1]."""
    sr, data = wavfile.read(filepath)
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    return sr, data / np.max(np.abs(data))

def save_audio(filepath, sr, data):
    """Save signal as 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    wavfile.write(filepath, sr, np.int16(data * 32767))

def calculate_snr(original, recovered):
    """Compute Signal-to-Noise Ratio in dB."""
    noise = original - recovered
    return 10 * np.log10(np.sum(original**2) / (np.sum(noise**2) + 1e-10))

def calculate_cr(N, m):
    """Compute compression ratio N/m."""
    return N / m