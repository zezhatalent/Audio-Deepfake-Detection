import numpy as np
import random


def add_noise(spectrogram, snr_db=20):
    """Add Gaussian noise to simulate background noise"""
    signal_power = np.mean(spectrogram ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), spectrogram.shape)
    return spectrogram + noise


def time_masking(spectrogram, num_masks=2, max_mask_length=20):
    """Apply time masking (SpecAugment style)"""
    n_time = spectrogram.shape[1]
    result = spectrogram.copy()

    for _ in range(num_masks):
        mask_len = min(random.randint(5, max_mask_length), n_time)
        start = random.randint(0, n_time - mask_len)
        result[:, start:start + mask_len] = 0
    return result


def frequency_masking(spectrogram, num_masks=2, max_mask_length=10):
    """Apply frequency masking (SpecAugment style)"""
    n_freq = spectrogram.shape[0]
    result = spectrogram.copy()

    for _ in range(num_masks):
        mask_len = min(random.randint(3, max_mask_length), n_freq)
        start = random.randint(0, n_freq - mask_len)
        result[start:start + mask_len, :] = 0
    return result


def band_limiting(spectrogram, low_freq_ratio=0.1, high_freq_ratio=0.9):
    """Simulate phone band-limiting (300-3400 Hz)"""
    n_freq = spectrogram.shape[0]
    low_idx = int(n_freq * low_freq_ratio)
    high_idx = int(n_freq * high_freq_ratio)
    result = spectrogram.copy()
    result[:low_idx, :] = 0
    result[high_idx:, :] = 0
    return result


def codec_compression(spectrogram, bitrate_level=0.5):
    """Simulate codec compression artifacts by quantizing"""
    # Simulate lossy compression by reducing precision
    min_val = spectrogram.min()
    max_val = spectrogram.max()
    normalized = (spectrogram - min_val) / (max_val - min_val + 1e-8)
    levels = max(2, int(256 * bitrate_level))
    quantized = np.round(normalized * (levels - 1)) / (levels - 1)
    return quantized * (max_val - min_val) + min_val


def apply_random_degradation(spectrogram, probability=0.5):
    """Apply random phone-call-like degradation"""
    if random.random() > probability:
        return spectrogram

    degradation_type = random.choice([
        'noise',
        'time_mask',
        'freq_mask',
        'band_limit',
        'codec'
    ])

    if degradation_type == 'noise':
        return add_noise(spectrogram, snr_db=random.uniform(15, 30))
    elif degradation_type == 'time_mask':
        return time_masking(spectrogram, num_masks=random.randint(1, 3))
    elif degradation_type == 'freq_mask':
        return frequency_masking(spectrogram, num_masks=random.randint(1, 2))
    elif degradation_type == 'band_limit':
        return band_limiting(spectrogram)
    elif degradation_type == 'codec':
        return codec_compression(spectrogram, bitrate_level=random.uniform(0.3, 0.8))

    return spectrogram


def augment_spectrogram(spectrogram, augment_config=None):
    """Apply full augmentation pipeline"""
    if augment_config is None:
        augment_config = {
            'noise_prob': 0.3,
            'time_mask_prob': 0.3,
            'freq_mask_prob': 0.3,
            'band_limit_prob': 0.2,
            'codec_prob': 0.2
        }

    result = spectrogram.copy()

    # Apply each augmentation with its probability
    if random.random() < augment_config['noise_prob']:
        result = add_noise(result, snr_db=random.uniform(15, 30))

    if random.random() < augment_config['time_mask_prob']:
        result = time_masking(result)

    if random.random() < augment_config['freq_mask_prob']:
        result = frequency_masking(result)

    if random.random() < augment_config['band_limit_prob']:
        result = band_limiting(result)

    if random.random() < augment_config['codec_prob']:
        result = codec_compression(result)

    return result


def create_augmented_dataset(base_dataset, augment_factor=2):
    """Create augmented dataset by applying degradations"""
    from app.synthetic_data import AudioDeepfakeDataset

    augmented_samples = []

    for sample in base_dataset:
        augmented_samples.append(sample)
        for _ in range(augment_factor - 1):
            augmented_spec = augment_spectrogram(sample["spectrogram"])
            augmented_samples.append({
                "spectrogram": augmented_spec,
                "label": sample["label"],
                "sample_type": sample["sample_type"] + "_aug",
                "id": len(augmented_samples)
            })

    return augmented_samples


if __name__ == "__main__":
    # Test augmentations
    spec = np.random.rand(128, 128).astype(np.float32)

    print("Testing augmentations...")
    noisy = add_noise(spec, snr_db=20)
    print(f"Noise added: {noisy.shape}")

    time_masked = time_masking(spec)
    print(f"Time masked: {time_masked.shape}")

    freq_masked = frequency_masking(spec)
    print(f"Freq masked: {freq_masked.shape}")

    band_limited = band_limiting(spec)
    print(f"Band limited: {band_limited.shape}")

    compressed = codec_compression(spec, bitrate_level=0.5)
    print(f"Codec compressed: {compressed.shape}")

    augmented = augment_spectrogram(spec)
    print(f"Randomly augmented: {augmented.shape}")