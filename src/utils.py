import numpy as np
from scipy.io import wavfile
import os

def load_audio(filepath):
    """Loads a mono audio file, normalizes it, and returns the sample rate and data."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Audio file not found: {filepath}")
        
    sample_rate, data = wavfile.read(filepath)
    if len(data.shape) > 1:
        data = data.mean(axis=1) # Convert to mono
        
    data = data / np.max(np.abs(data)) # Normalize
    return sample_rate, data

def save_audio(filepath, sample_rate, data):
    """Saves normalized audio data back to a 16-bit PCM .wav file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data_int16 = np.int16(data * 32767)
    wavfile.write(filepath, sample_rate, data_int16)

def calculate_snr(original, recovered):
    """Calculates SNR in dB based on the paper's formula."""
    numerator = np.sum(original ** 2)
    denominator = np.sum((original - recovered) ** 2)
    if denominator == 0:
        return float('inf')
    return 10 * np.log10(numerator / denominator)

def calculate_cr(N, m):
    """Calculates the Compression Ratio."""
    return N / m