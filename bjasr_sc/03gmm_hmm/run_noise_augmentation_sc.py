"""Compare repeated clean speech and SNR-controlled noisy training speech."""

# [AI 도움] OpenAI Codex로 파형 증강과 기존 특징 실험 실행기의 연결을 작성했다.
import argparse
import csv
import hashlib
import importlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

import run_feature_experiment_sc as experiment
from feature_postprocess_sc import apply_steps

FEATURE_DIR = Path(__file__).resolve().parent.parent / "01compute_features"


def read_wave(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(float)


def synthetic_noise(size, rng):
    """Generate colored noise with slow level variation."""
    freqs = np.fft.rfftfreq(size, d=1 / 16000)
    exponent = rng.uniform(0.4, 1.4)
    spectrum = np.fft.rfft(rng.standard_normal(size))
    colored = np.fft.irfft(spectrum / np.maximum(freqs, 60) ** (exponent / 2), n=size)
    gain = np.interp(np.arange(size), np.linspace(0, size - 1, 8), rng.uniform(0.3, 1.0, 8))
    return colored * gain


def mix_at_snr(clean, noise, snr_db):
    """Set full-utterance RMS SNR, preserving it when reducing peaks."""
    noise = noise - noise.mean()
    signal_rms = np.sqrt(np.mean((clean - clean.mean()) ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    if min(signal_rms, noise_rms) == 0:
        raise ValueError("Cannot set SNR for a silent clip")
    mixed = clean + noise * (signal_rms / (noise_rms * 10 ** (snr_db / 20)))
    peak = np.max(np.abs(mixed))
    return mixed * min(1, 32767 / peak)


def noise_clip(waveform, size, rng):
    if len(waveform) < size:
        return np.resize(waveform, size), 0
    last_start = len(waveform) - size
    for _ in range(32):
        start = int(rng.integers(last_start + 1))
        clip = waveform[start:start + size]
        if np.std(clip) >= 1.0:
            return clip, start
    # Sparse recordings can have long silent regions between events.
    starts = sorted(set(range(0, last_start + 1, max(1, size // 2))) | {last_start})
    start = max(starts, key=lambda offset: np.std(waveform[offset:offset + size]))
    return waveform[start:start + size], start


def prepare_train(original, steps, output, options, labels_path):
    labels = dict(line.split(maxsplit=1) for line in options.labels.read_text().splitlines())
    wavs = {
        utt: FEATURE_DIR / path for utt, path in (
            line.split(maxsplit=1) for line in
            (FEATURE_DIR / "../data/label/train/wav.scp").read_text().splitlines()
        )
    }
    rng = np.random.default_rng(options.seed)
    np.random.seed(options.seed)
    sys.path.insert(0, str(FEATURE_DIR))
    extractor = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    sources = [(path, read_wave(path)) for path in options.noise_wav]
    for path, waveform in sources:
        if len(waveform) == 0 or np.std(waveform) == 0:
            raise ValueError(f"Noise WAV file has no varying signal: {path}")
    original_labels = labels.copy()
    extra = []
    with (output / "augmentation.tsv").open("w", newline="") as handle:
        manifest = csv.writer(handle, delimiter="\t")
        manifest.writerow(["id", "original_id", "source", "start_sample", "snr_db"])
        for utt, path, frames, dims in original:
            variant = utt + "__aug"
            if variant in labels:
                raise ValueError(f"Duplicate augmented label: {variant}")
            labels[variant] = original_labels[utt]
            if options.control:
                extra.append([variant, path, frames, dims])
                manifest.writerow([variant, utt, "clean-repeat", "", ""])
                continue
            clean = read_wave(wavs[utt])
            snr = float(rng.choice(options.snr))
            if sources:
                source, waveform = sources[int(rng.integers(len(sources)))]
                noise, start = noise_clip(waveform, len(clean), rng)
                source = str(source)
            else:
                noise, start = synthetic_noise(len(clean), rng), ""
                source = "synthetic-colored"
            feat = apply_steps(extractor.ComputeMFCC(mix_at_snr(clean, noise, snr)), steps)
            destination = output / "feats" / "train" / (variant + ".bin")
            destination.parent.mkdir(parents=True, exist_ok=True)
            feat.tofile(destination)
            extra.append([variant, str(destination.resolve()), str(feat.shape[0]), str(feat.shape[1])])
            manifest.writerow([variant, utt, source, start, snr])
    labels_path.write_text("".join(f"{utt} {phones}\n" for utt, phones in labels.items()))
    (output / "augmentation.json").write_text(json.dumps({
        "seed": options.seed, "snr_db": options.snr, "clean_repeat": options.control,
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p, _ in sources},
    }, indent=2) + "\n")
    entries = original + extra
    (output / "feats/train/feats.scp").write_text("".join(" ".join(e) + "\n" for e in entries))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--control", action="store_true", help="repeat clean examples")
    parser.add_argument("--noise-wav", action="append", type=Path, default=[])
    parser.add_argument("--snr", nargs="+", type=float, default=[15, 20, 25])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels", type=Path, default=Path("exp/data/train/text_int"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mixtures", choices=["1", "2", "4", "8"], default="4")
    parser.add_argument("--iterations", type=int, default=10)
    options = parser.parse_args()
    if options.control and options.noise_wav:
        parser.error("--control cannot be combined with --noise-wav")
    if options.workers < 1 or options.iterations < 1 or not np.all(np.isfinite(options.snr)):
        parser.error("workers and iterations must be positive and SNR must be finite")

    process_split = experiment.process_split
    labels_path = Path("exp/feature-experiments") / options.name / "augmented_text_int"

    def process_augmented_split(split, steps, output):
        original = process_split(split, steps, output)
        if split == "train":
            return prepare_train(original, steps, output, options, labels_path)
        return original

    experiment.process_split = process_augmented_split
    sys.argv[1:] = [
        "--name", options.name, "--steps", "delta2,cmvn",
        "--workers", str(options.workers), "--mixtures", options.mixtures,
        "--iterations", str(options.iterations), "--labels", str(labels_path),
    ]
    experiment.main()


if __name__ == "__main__":
    main()
