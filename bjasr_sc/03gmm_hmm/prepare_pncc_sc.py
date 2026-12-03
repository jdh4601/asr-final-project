"""Prepare PNCC-based features for the fixed speaker-disjoint HMM experiment."""

# [AI 도움] OpenAI Codex로 Kim·Stern(2016) §II 기반 NumPy 특징과 검증 분할을 작성했다.
# Source: https://www.cs.cmu.edu/~robust/Papers/KimStern16.pdf
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from feature_postprocess_sc import apply_steps
from prepare_endpoint_sc import write_feature
from prepare_word_hmm_sc import STEPS, speaker, write_scp
from run_noise_augmentation_sc import FEATURE_DIR, mix_at_snr, read_wave
from run_word_hmm_sc import load_rows


SAMPLE_RATE = 16000
FRAME_SIZE = 400
FRAME_SHIFT = 160
FFT_SIZE = 1024
CHANNELS = 40
COEFFICIENTS = 13


def gammatone_power_bank():
    """Unit-area approximation to fourth-order gammatone squared responses."""
    low_erb, high_erb = np.log1p(0.00437 * np.array([200.0, 8000.0]))
    centers = np.expm1(np.linspace(low_erb, high_erb, CHANNELS)) / 0.00437
    bandwidth = 1.019 * 24.7 * (1 + 0.00437 * centers)
    frequency = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    relative_frequency = (frequency[None, :] - centers[:, None]) / bandwidth[:, None]
    power = (1 + relative_frequency ** 2) ** -4
    power[power < power.max(axis=1, keepdims=True) * 0.005 ** 2] = 0
    return power / power.sum(axis=1, keepdims=True)


def dct_basis():
    channel = np.arange(CHANNELS) + 0.5
    quefrency = np.arange(COEFFICIENTS)[:, None]
    basis = np.sqrt(2 / CHANNELS) * np.cos(np.pi * quefrency * channel / CHANNELS)
    basis[0] /= np.sqrt(2)
    return basis


def lower_envelope(values, init_scale):
    """Kim and Stern Eq. (4) with a slower upward than downward response."""
    result = np.empty_like(values)
    result[0] = values[0] * init_scale
    for i in range(1, len(values)):
        previous = result[i - 1]
        coefficient = np.where(values[i] >= previous, 0.999, 0.5)
        result[i] = previous + (1 - coefficient) * (values[i] - previous)
    return result


def channel_weights(short_power):
    """Medium-time suppression, temporal masking, and channel smoothing."""
    padded = np.pad(short_power, ((2, 2), (0, 0)), mode="edge")
    medium = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0).mean(axis=-1)
    background = lower_envelope(medium, 0.9)
    rectified = np.maximum(medium - background, 0)
    floor = lower_envelope(rectified, 1.0)
    peak = np.empty_like(rectified)
    peak[0] = rectified[0]
    for i in range(1, len(rectified)):
        peak[i] = np.maximum(0.85 * peak[i - 1], rectified[i])
    previous_peak = np.vstack([np.zeros((1, CHANNELS)), peak[:-1]])
    masked = np.where(rectified >= 0.85 * previous_peak, rectified, 0.2 * previous_peak)
    response = np.where(medium >= 2 * background, np.maximum(masked, floor), floor)
    weights = np.divide(response, medium, out=np.zeros_like(medium), where=medium > 0)
    smooth = np.empty_like(weights)
    for i in range(CHANNELS):
        smooth[:, i] = weights[:, max(0, i - 4):i + 5].mean(axis=1)
    return smooth


class PNCC:
    def __init__(self):
        self.bank = gammatone_power_bank()
        self.dct = dct_basis()
        self.window = np.hamming(FRAME_SIZE)

    def cepstra(self, waveform):
        waveform = np.asarray(waveform, dtype=np.float64)
        if waveform.ndim != 1 or len(waveform) == 0 or not np.isfinite(waveform).all():
            raise ValueError("Expected a nonempty finite mono waveform")
        if len(waveform) < FRAME_SIZE:
            waveform = np.pad(waveform, (0, FRAME_SIZE - len(waveform)))
        emphasized = waveform.copy()
        emphasized[0] *= 1 - 0.97
        emphasized[1:] -= 0.97 * waveform[:-1]
        frames = np.lib.stride_tricks.sliding_window_view(emphasized, FRAME_SIZE)[::FRAME_SHIFT]
        spectrum = np.fft.rfft(frames * self.window, n=FFT_SIZE)
        power = np.einsum("tf,cf->tc", np.abs(spectrum) ** 2, self.bank)
        suppressed = power * channel_weights(power)
        average = suppressed.mean()
        normalized = suppressed / average if average > 0 else np.zeros_like(suppressed)
        compressed = normalized ** (1 / 15)
        return np.einsum("tc,kc->tk", compressed, self.dct)

    def features(self, waveform):
        return apply_steps(self.cepstra(waveform), STEPS)


def restore_noise(rows, clean_wavs, metadata, noise_root):
    sys.path.insert(0, str(FEATURE_DIR))
    mfcc = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    np.random.seed(metadata["seed"])
    noise = {}
    for name, sha256 in metadata["noise_sha256"].items():
        path = noise_root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"Noise checksum mismatch: {path}")
        noise[name] = read_wave(path)
    if [row[0] for row in rows] != [row[0] for row in metadata["noise_segments"]]:
        raise ValueError("Noise audit and validation manifest have different ordering")
    for (utt, _, old), (_, name, offset) in zip(rows, metadata["noise_segments"]):
        clean = read_wave(FEATURE_DIR / clean_wavs[utt])
        background = noise[name]
        if len(background) < len(clean):
            if offset != 0:
                raise ValueError(f"Unexpected offset for repeated noise: {utt}")
            clip = np.resize(background, len(clean))
        else:
            clip = background[offset:offset + len(clean)]
        if len(clip) != len(clean):
            raise ValueError(f"Invalid noise window: {utt}")
        waveform = mix_at_snr(clean, clip, metadata["snr_db"])
        if not np.array_equal(apply_steps(mfcc.ComputeMFCC(waveform), STEPS), old):
            raise ValueError(f"Validation waveform did not reproduce existing features: {utt}")
        yield utt, waveform, old.shape


def checked_feature(extractor, utt, waveform, shape):
    features = extractor.features(waveform)
    if features.shape != shape or not np.isfinite(features).all():
        raise ValueError(f"PNCC shape or finiteness mismatch for {utt}")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("exp/word-hmm-split"))
    parser.add_argument("--noise-root", type=Path, default=Path("exp/esc50-validation"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    clean_splits = ("train-all", "train", "valid-clean")
    rows = {split: load_rows(args.split / f"{split}.scp") for split in clean_splits}
    ids = {split: [row[0] for row in manifest] for split, manifest in rows.items()}
    noisy_rows = load_rows(args.split / "valid-noisy.scp")
    training = set(ids["train"])
    validation = set(ids["valid-clean"])
    if ({speaker(utt) for utt in training} & {speaker(utt) for utt in validation}
            or training | validation != set(ids["train-all"])
            or ids["valid-clean"] != [row[0] for row in noisy_rows]):
        raise ValueError("The source manifests do not preserve the fixed speaker split")

    wavs = dict(line.split(maxsplit=1) for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    if set(wavs) != set(ids["train-all"]):
        raise ValueError("Original waveform manifest differs from the established split")
    args.output.mkdir(parents=True, exist_ok=False)
    extractor = PNCC()
    cached = {}
    for utt, _, old in rows["train-all"]:
        features = checked_feature(extractor, utt, read_wave(FEATURE_DIR / wavs[utt]), old.shape)
        cached[utt] = write_feature(args.output, "train-all", utt, features)
    for split in clean_splits:
        write_scp(args.output / f"{split}.scp", [cached[utt] for utt in ids[split]])

    metadata_path = args.split / "split.json"
    metadata = json.loads(metadata_path.read_text())
    noisy = [
        write_feature(args.output, "valid-noisy", utt, checked_feature(extractor, utt, waveform, shape))
        for utt, waveform, shape in restore_noise(noisy_rows, wavs, metadata, args.noise_root)
    ]
    write_scp(args.output / "valid-noisy.scp", noisy)
    summary = {
        "seconds": time.monotonic() - start,
        "utterances": {**{split: len(items) for split, items in ids.items()}, "valid-noisy": len(noisy)},
        "source_split_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "finite": True,
        "restored_noisy_waveforms_verified": len(noisy),
    }
    (args.output / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
