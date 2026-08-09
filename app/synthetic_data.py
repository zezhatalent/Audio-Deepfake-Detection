import json
import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader


class AudioDeepfakeDataset(Dataset):
    """Synthetic audio deepfake dataset using spectrogram representations"""

    def __init__(self, num_samples=1000, sample_rate=16000, duration=3.0, transform=None):
        self.num_samples = num_samples
        self.sample_rate = sample_rate
        self.duration = duration
        self.transform = transform
        self.n_fft = 512
        self.hop_length = 256
        self.n_mels = 128

        # Generate synthetic spectrograms
        self.samples = self._generate_spectrograms()

    def _generate_spectrograms(self):
        samples = []
        rng = np.random.default_rng(42)

        # Create synthetic representations for genuine and fake speech
        for i in range(self.num_samples):
            # Genuine speech - natural harmonic structure
            if i < self.num_samples // 2:
                # Class 0: genuine
                spectrogram = self._generate_genuine_spectrogram(rng)
                label = 0
                sample_type = "genuine"
            else:
                # Class 1: fake/deepfake
                spectrogram = self._generate_fake_spectrogram(rng)
                label = 1
                sample_type = "fake"

            samples.append({
                "spectrogram": spectrogram,
                "label": label,
                "sample_type": sample_type,
                "id": i
            })

        return samples

    def _generate_genuine_spectrogram(self, rng):
        """Generate synthetic genuine speech spectrogram"""
        n_freq = self.n_mels
        n_time = int(self.duration * self.sample_rate / self.hop_length) + 1

        spectrogram = np.zeros((n_freq, n_time))

        # Fundamental frequency and harmonics (natural speech)
        f0 = rng.uniform(80, 300)
        for h in range(1, 20):
            freq_idx = min(int(h * f0 / (self.sample_rate / 2) * n_freq), n_freq - 1)
            amplitude = rng.uniform(0.3, 1.0) / (h ** 0.8)
            spectrogram[freq_idx, :] += amplitude * rng.uniform(0.8, 1.2, n_time)

        # Add natural variation
        spectrogram += rng.normal(0, 0.05, (n_freq, n_time))
        spectrogram = np.clip(spectrogram, 0, 1)

        return spectrogram.astype(np.float32)

    def _generate_fake_spectrogram(self, rng):
        """Generate synthetic fake/deepfake speech spectrogram"""
        n_freq = self.n_mels
        n_time = int(self.duration * self.sample_rate / self.hop_length) + 1

        spectrogram = np.zeros((n_freq, n_time))

        # Deepfake artifacts - unnaturally smooth or regular
        f0 = rng.uniform(80, 300)
        for h in range(1, 20):
            freq_idx = min(int(h * f0 / (self.sample_rate / 2) * n_freq), n_freq - 1)
            amplitude = rng.uniform(0.3, 1.0) / (h ** 0.8)
            # Fake has more regular, less natural amplitude variation
            spectrogram[freq_idx, :] += amplitude * np.ones(n_time)

        # Add synthetic artifacts - unnatural smoothness
        spectrogram += rng.normal(0, 0.02, (n_freq, n_time))
        spectrogram = np.clip(spectrogram, 0, 1)

        return spectrogram.astype(np.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """Return (spectrogram_tensor, label) for DataLoader.

        The spectrogram tensor is 2D (n_mels, n_time); the classifier reshapes
        it according to its own model type (1D ResNet vs 2D CNN).
        """
        sample = self.samples[idx]
        spectrogram = sample["spectrogram"]
        label = sample["label"]

        spectrogram = torch.tensor(spectrogram)

        if self.transform:
            spectrogram = self.transform(spectrogram)

        return spectrogram, label

    def get_sample(self, idx):
        """Return the raw sample dict for a given index."""
        return self.samples[idx]

    def __iter__(self):
        """Iterate over raw sample dicts (spectrogram, label, sample_type, id)."""
        return iter(self.samples)


def create_dataloaders(num_train=800, num_val=200, batch_size=32, num_workers=0):
    """Create train and validation dataloaders"""
    train_dataset = AudioDeepfakeDataset(num_samples=num_train)
    val_dataset = AudioDeepfakeDataset(num_samples=num_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader


def generate_sample_genuine(num_samples=10):
    """Generate sample genuine spectrograms for testing"""
    rng = np.random.default_rng(123)
    ds = AudioDeepfakeDataset(num_samples=0)  # instance used only for the generator methods
    samples = []
    for _ in range(num_samples):
        samples.append(ds._generate_genuine_spectrogram(rng))
    return samples


def generate_sample_fake(num_samples=10):
    """Generate sample fake spectrograms for testing"""
    rng = np.random.default_rng(123)
    ds = AudioDeepfakeDataset(num_samples=0)
    samples = []
    for _ in range(num_samples):
        samples.append(ds._generate_fake_spectrogram(rng))
    return samples


# --------------------------------------------------------------------------
# Synthetic waveform generation + on-disk data (data/synthetic_audio,
# data/test_cases).  All audio is synthetic numpy arrays - no real files.
# --------------------------------------------------------------------------

def generate_synthetic_waveform(sample_rate=16000, duration=3.0, is_fake=False, rng=None):
    """Generate a synthetic speech-like waveform (numpy, no librosa).

    Genuine speech: harmonic stack with natural amplitude modulation, pitch
    jitter and phase drift (unvoiced micro-fluctuations).
    Deepfake/cloned speech: unnaturally regular harmonics with near-constant
    amplitude - the classic vocoder smoothness artifact.

    Returns a float32 1-D numpy array of length int(sample_rate * duration).
    """
    rng = rng if rng is not None else np.random.default_rng()
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate
    f0 = rng.uniform(90.0, 240.0)
    waveform = np.zeros(n, dtype=np.float64)

    for h in range(1, 24):
        amp = rng.uniform(0.2, 1.0) / (h ** 0.9)
        if is_fake:
            # Regular harmonics, fixed phase -> unnaturally stable voice
            phase = rng.uniform(0.0, 2.0 * np.pi)
            waveform += amp * np.sin(2.0 * np.pi * h * f0 * t + phase)
        else:
            # Natural micro-modulation
            am = 1.0 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.5, 2.5) * t
                                     + rng.uniform(0.0, 2.0 * np.pi))
            jitter = 1.0 + 0.02 * np.sin(2.0 * np.pi * rng.uniform(4.0, 8.0) * t)
            phase = rng.uniform(0.0, 2.0 * np.pi) + 0.06 * np.sin(
                2.0 * np.pi * rng.uniform(1.0, 3.0) * t)
            waveform += amp * am * jitter * np.sin(2.0 * np.pi * h * f0 * t + phase)

    # Light noise floor + normalise
    waveform += rng.normal(0.0, 0.01, n)
    peak = np.max(np.abs(waveform)) + 1e-8
    waveform = waveform / peak * 0.9
    return waveform.astype(np.float32)


def _data_dir(subdir):
    return Path(__file__).resolve().parent.parent / "data" / subdir


def generate_synthetic_audio_files(num_genuine=8, num_fake=8, out_dir=None,
                                   sample_rate=16000, duration=3.0, seed=2026):
    """Generate a small set of synthetic genuine/fake audio feature files (.npz).

    Each .npz contains:
      waveform        - synthetic speech waveform (float32 numpy array)
      mel_spectrogram - log-mel feature matrix (n_mels x n_time)
      mfcc            - MFCC feature matrix
      sample_rate     - sample rate
      label           - 0 genuine / 1 fake
      sample_type     - "genuine" or "fake"

    Files are saved to data/synthetic_audio/.
    """
    from app.feature_extractor import mel_spectrogram_from_waveform, extract_mfcc

    out_dir = Path(out_dir) if out_dir is not None else _data_dir("synthetic_audio")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records = []

    def _save(prefix, i, is_fake):
        waveform = generate_synthetic_waveform(sample_rate, duration, is_fake=is_fake, rng=rng)
        mel = mel_spectrogram_from_waveform(waveform, sample_rate)
        mfcc = extract_mfcc(waveform, sample_rate)
        fname = f"{prefix}_{i:02d}.npz"
        path = out_dir / fname
        np.savez_compressed(
            path,
            waveform=waveform,
            mel_spectrogram=mel.astype(np.float32),
            mfcc=mfcc.astype(np.float32),
            sample_rate=sample_rate,
            label=1 if is_fake else 0,
            sample_type="fake" if is_fake else "genuine",
        )
        return path, fname

    for i in range(1, num_genuine + 1):
        path, fname = _save("genuine", i, False)
        records.append({"file": str(path), "fname": fname, "label": 0, "type": "genuine"})
    for i in range(1, num_fake + 1):
        path, fname = _save("fake", i, True)
        records.append({"file": str(path), "fname": fname, "label": 1, "type": "fake"})

    return records


def generate_test_cases(num_genuine=6, num_fake=6, data_dir=None, out_dir=None,
                        sample_rate=16000, duration=3.0, seed=2026):
    """Create data/test_cases/test_cases.json listing sample inputs + expected labels.

    The test cases reference the .npz files written to data/synthetic_audio/.
    """
    records = generate_synthetic_audio_files(
        num_genuine=num_genuine, num_fake=num_fake, out_dir=data_dir,
        sample_rate=sample_rate, duration=duration, seed=seed,
    )

    test_cases = []
    for r in records:
        test_cases.append({
            "id": r["fname"].replace(".npz", ""),
            "type": r["type"],
            "expected_label": r["label"],
            "file": r["file"],
        })

    rng = np.random.default_rng(seed)
    rng.shuffle(test_cases)

    payload = {
        "description": "Synthetic audio test cases for Audio Deepfake Detection",
        "generated_by": "app.synthetic_data.generate_test_cases",
        "sample_rate": sample_rate,
        "duration_sec": duration,
        "num_cases": len(test_cases),
        "test_cases": test_cases,
    }

    out_dir = Path(out_dir) if out_dir is not None else _data_dir("test_cases")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "test_cases.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def generate_data(num_genuine=8, num_fake=8, num_test_genuine=6, num_test_fake=6,
                  sample_rate=16000, duration=3.0, seed=2026):
    """Convenience: generate both data/synthetic_audio and data/test_cases."""
    audio_records = generate_synthetic_audio_files(
        num_genuine=num_genuine, num_fake=num_fake,
        sample_rate=sample_rate, duration=duration, seed=seed,
    )
    test_payload = generate_test_cases(
        num_genuine=num_test_genuine, num_fake=num_test_fake,
        sample_rate=sample_rate, duration=duration, seed=seed,
    )
    return {
        "audio_files": len(audio_records),
        "test_cases": test_payload["num_cases"],
        "audio_dir": str(_data_dir("synthetic_audio")),
        "test_cases_file": str(_data_dir("test_cases") / "test_cases.json"),
    }


if __name__ == "__main__":
    import sys
    if "--generate-data" in sys.argv:
        result = generate_data()
        print("Generated synthetic data:")
        for k, v in result.items():
            print(f"  {k}: {v}")
    else:
        print("Creating synthetic dataset...")
        train_loader, val_loader = create_dataloaders()
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")

        # Show a batch
        for batch_idx, (spectrograms, labels) in enumerate(train_loader):
            print(f"Batch {batch_idx}: {spectrograms.shape}, labels: {labels[:5]}")
            break
