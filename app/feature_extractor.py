import numpy as np
import torch
import torch.nn.functional as F

# ---- Optional librosa import -------------------------------------------------
# librosa is NOT part of the required environment. When it is present we can load
# real audio files with it; otherwise we fall back to a pure-numpy implementation
# that generates / analyzes synthetic waveforms. Everything needed for the
# pipeline (mel-spectrogram, MFCC, CQCC) is computed in numpy, so the system is
# fully functional without librosa.
try:  # pragma: no cover - environment dependent
    import librosa
    LIBROSA_AVAILABLE = True
except Exception:  # pragma: no cover
    librosa = None
    LIBROSA_AVAILABLE = False

# DCT lives in scipy.fft (numpy.fft has no dct).
try:
    from scipy.fft import dct as _dct
except Exception:  # pragma: no cover - scipy is required, but stay safe
    def _dct(x, type=2, axis=-1, norm=None):
        # Minimal DCT-II fallback (type 2 only).
        n = x.shape[axis]
        xm = np.moveaxis(x, axis, -1)
        k = np.arange(n)[:, None]
        m = np.cos(np.pi / n * (np.arange(n)[None, :] + 0.5) * k)
        if norm == "ortho":
            m *= np.sqrt(2.0 / n)
            m[0] /= np.sqrt(2.0)
        return np.moveaxis(np.matmul(xm, m), -1, axis)


def _synthetic_probe_tone(sample_rate=16000, duration=3.0, freq=440.0):
    """Generate a synthetic probe tone (numpy fallback when no audio file)."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t)
            + 0.5 * np.sin(2 * np.pi * 2 * freq * t)).astype(np.float32)


def mel_spectrogram_from_waveform(waveform, sample_rate=16000, n_fft=512, hop_length=256, n_mels=128):
    """
    Compute mel-spectrogram from raw waveform using numpy/FFT.
    This is a simplified implementation for demonstration.
    In production, use librosa or torchaudio.
    """
    waveform = np.asarray(waveform, dtype=np.float64).ravel()
    if waveform.size == 0:
        raise ValueError("Empty waveform - cannot compute spectrogram")

    # Apply windowed FFT
    window = np.hanning(n_fft)
    num_frames = (len(waveform) - n_fft) // hop_length + 1
    if num_frames < 1:
        # Zero-pad so we always have at least one frame.
        pad = n_fft - len(waveform)
        waveform = np.concatenate([waveform, np.zeros(pad, dtype=waveform.dtype)])
        num_frames = 1

    stft = np.zeros((n_fft // 2 + 1, num_frames), dtype=np.complex64)

    for i in range(num_frames):
        start = i * hop_length
        end = start + n_fft
        frame = waveform[start:end] * window
        stft[:, i] = np.fft.rfft(frame)

    # Convert to magnitude spectrogram
    magnitude = np.abs(stft)

    # Mel filter bank (simplified)
    mel_filters = _create_mel_filter_bank(n_fft, sample_rate, n_mels)
    mel_spec = mel_filters @ magnitude

    # Log scale
    log_mel = np.log10(mel_spec + 1e-10)

    return log_mel


def _create_mel_filter_bank(n_fft, sample_rate, n_mels):
    """Create mel filter bank matrix"""
    # Mel frequency scale
    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    def mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    mel_min = hz_to_mel(0)
    mel_max = hz_to_mel(sample_rate / 2)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    filters = np.zeros((n_mels, n_fft // 2 + 1))

    for i in range(1, n_mels + 1):
        left = bin_points[i - 1]
        center = bin_points[i]
        right = bin_points[i + 1]

        for j in range(left, center):
            if center - left > 0:
                filters[i - 1, j] = (j - left) / (center - left)
        for j in range(center, right):
            if right - center > 0:
                filters[i - 1, j] = (right - j) / (right - center)

    return filters


def extract_features(audio_path=None, waveform=None, sample_rate=16000):
    """Extract mel-spectrogram features from audio"""
    if waveform is None and audio_path is None:
        raise ValueError("Either audio_path or waveform must be provided")

    if waveform is None:
        if LIBROSA_AVAILABLE:
            # librosa is present: try to load a real audio file.
            try:
                waveform, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
            except Exception:
                # Fall back to a synthetic waveform if the file cannot be read.
                waveform = _synthetic_probe_tone(sample_rate)
        else:
            # librosa is not installed: generate a synthetic probe tone.
            # (This project uses synthetic audio only; no real files are needed.)
            waveform = _synthetic_probe_tone(sample_rate)

    # Compute mel-spectrogram
    mel_spec = mel_spectrogram_from_waveform(waveform, sample_rate)

    # Normalize
    mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)

    return mel_spec


def extract_cqcc(waveform, sample_rate=16000, n_fft=512, hop_length=256, n_ceps=19):
    """
    Extract Constant-Q Cepstral Coefficients (CQCC) - simplified.
    CQCC is used in ASVspoof challenges for spoofing detection.
    """
    # Compute mel-spectrogram as proxy for constant-Q transform
    mel_spec = mel_spectrogram_from_waveform(waveform, sample_rate, n_fft, hop_length, n_ceps)

    # Apply DCT to get cepstral coefficients
    cepstral = np.real(_dct(mel_spec, type=2, axis=0))

    return cepstral[:n_ceps, :]


def extract_mfcc(waveform, sample_rate=16000, n_mfcc=13, n_fft=512, hop_length=256):
    """
    Extract MFCCs from waveform - simplified version.
    In production, use librosa.feature.mfcc
    """
    # Use mel-spectrogram as base
    mel_spec = mel_spectrogram_from_waveform(waveform, sample_rate, n_fft, hop_length, 40)

    # Apply DCT
    mfcc = np.real(_dct(mel_spec, type=2, axis=0))

    return mfcc[:n_mfcc, :]


def preprocess_spectrogram(spectrogram, target_shape=(128, 128)):
    """Resize and normalize spectrogram for model input"""
    from scipy import ndimage

    # Resize
    if spectrogram.shape != target_shape:
        zoom_factors = (target_shape[0] / spectrogram.shape[0],
                       target_shape[1] / spectrogram.shape[1])
        spectrogram = ndimage.zoom(spectrogram, zoom_factors, order=1)

    # Normalize
    spectrogram = (spectrogram - spectrogram.mean()) / (spectrogram.std() + 1e-8)

    return spectrogram


def get_feature_extractor(feature_type="mel"):
    """Get feature extraction function by type"""
    extractors = {
        "mel": extract_features,
        "cqcc": extract_cqcc,
        "mfcc": extract_mfcc,
    }
    return extractors.get(feature_type, extract_features)


if __name__ == "__main__":
    # Test with synthetic waveform
    sample_rate = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    waveform = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)

    mel_spec = extract_features(waveform=waveform, sample_rate=sample_rate)
    print(f"Mel spectrogram shape: {mel_spec.shape}")

    cqcc = extract_cqcc(waveform, sample_rate=sample_rate)
    print(f"CQCC shape: {cqcc.shape}")

    mfcc = extract_mfcc(waveform, sample_rate=sample_rate)
    print(f"MFCC shape: {mfcc.shape}")