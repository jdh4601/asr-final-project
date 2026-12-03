"""Compare PNCC and alternative auditory cepstral front ends on the fixed split."""

# [AI 도움] OpenAI Codex로 특징 변형, 파형 검증, 무라벨 특징 추출기를 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from feature_postprocess_sc import add_deltas, apply_steps, cmvn
from prepare_endpoint_sc import write_feature
from prepare_pncc_sc import (
    CHANNELS, FFT_SIZE, FRAME_SHIFT, FRAME_SIZE, PNCC, SAMPLE_RATE,
    channel_weights, lower_envelope, restore_noise,
)
from prepare_word_hmm_sc import STEPS, speaker, write_scp
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


VARIANTS = ("power-third", "no-mask", "rasta", "wiener", "pcen")
REFINEMENTS = ("low-80", "delta-four", "clipped")


def low_frequency_bank():
    low, high = np.log1p(0.00437 * np.array([80.0, SAMPLE_RATE / 2]))
    centers = np.expm1(np.linspace(low, high, CHANNELS)) / 0.00437
    bandwidth = 1.019 * 24.7 * (1 + 0.00437 * centers)
    hz = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    power = (1 + ((hz[None, :] - centers[:, None]) / bandwidth[:, None]) ** 2) ** -4
    power[power < power.max(axis=1, keepdims=True) * 0.005 ** 2] = 0
    return power / power.sum(axis=1, keepdims=True)


def rasta(power):
    # Relative floor keeps the log band powers finite under gain changes.
    floor = np.maximum(power.mean(axis=0) * 0.001, np.finfo(float).tiny)
    log_power = np.log(np.maximum(power, floor))
    padded = np.pad(log_power, ((4, 0), (0, 0)), mode="edge")
    taps = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    recent = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0)
    response = np.einsum("tck,k->tc", recent, taps)
    for frame in range(1, len(response)):
        response[frame] += 0.94 * response[frame - 1]
    return response


def unmasked_power(power):
    padded = np.pad(power, ((2, 2), (0, 0)), mode="edge")
    medium = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0).mean(axis=-1)
    residual = np.maximum(medium - lower_envelope(medium, 0.9), 0.05 * medium)
    weights = np.divide(residual, medium, out=np.zeros_like(medium), where=medium > 0)
    smooth = np.stack(
        [weights[:, max(0, band - 4):band + 5].mean(axis=1) for band in range(CHANNELS)],
        axis=1,
    )
    return power * smooth


def wiener_power(power):
    count = max(1, len(power) // 5)
    quiet = np.argsort(power.sum(axis=1), kind="stable")[:count]
    background = power[quiet].mean(axis=0)
    proportion = np.divide(background, power, out=np.ones_like(power), where=power > 0)
    gain = np.maximum(1 - proportion, 0.08)
    return power * gain ** 2


def pcen(power):
    # Wang et al. ICASSP 2017, Eq. 1-2. Energy normalization fixes the epsilon scale.
    average = power.mean()
    normalized = power / average if average > 0 else np.zeros_like(power)
    smooth = np.empty_like(normalized)
    smooth[0] = normalized[0]
    for frame in range(1, len(smooth)):
        smooth[frame] = 0.975 * smooth[frame - 1] + 0.025 * normalized[frame]
    gain_controlled = normalized / (1e-6 + smooth) ** 0.98
    return np.sqrt(gain_controlled + 2) - np.sqrt(2)


class AuditoryVariants(PNCC):
    def __init__(self):
        super().__init__()
        self.low_bank = low_frequency_bank()

    def power(self, waveform, bank=None):
        waveform = np.asarray(waveform, dtype=np.float64)
        if waveform.ndim != 1 or len(waveform) == 0 or not np.isfinite(waveform).all():
            raise ValueError("Expected a nonempty finite mono waveform")
        waveform = np.pad(waveform, (0, max(FRAME_SIZE - len(waveform), 0)))
        emphasized = waveform.copy()
        emphasized[0] *= 1 - 0.97
        emphasized[1:] -= 0.97 * waveform[:-1]
        frames = np.lib.stride_tricks.sliding_window_view(emphasized, FRAME_SIZE)[::FRAME_SHIFT]
        spectrum = np.fft.rfft(frames * self.window, n=FFT_SIZE)
        return np.einsum("tf,cf->tc", np.abs(spectrum) ** 2, self.bank if bank is None else bank)

    def features_for(self, waveform, variant):
        bank = self.low_bank if variant == "low-80" else self.bank
        return self.from_power(self.power(waveform, bank), variant)

    def from_power(self, power, variant):
        if variant == "rasta":
            compressed = rasta(power)
        elif variant == "pcen":
            compressed = pcen(power)
        else:
            if variant == "power-third":
                suppressed = power * channel_weights(power)
                exponent = 1 / 3
            elif variant == "no-mask":
                suppressed = unmasked_power(power)
                exponent = 1 / 15
            elif variant == "wiener":
                suppressed = wiener_power(power)
                exponent = 1 / 3
            elif variant in REFINEMENTS:
                suppressed = power * channel_weights(power)
                exponent = 1 / 15
            else:
                raise ValueError(f"Unknown feature variant: {variant}")
            average = suppressed.mean()
            normalized = suppressed / average if average > 0 else np.zeros_like(suppressed)
            compressed = normalized ** exponent
        raw = np.einsum("tc,kc->tk", compressed, self.dct)
        if variant == "delta-four":
            return cmvn(add_deltas(raw, window=4)).astype(np.float32)
        if variant == "clipped":
            dynamic = add_deltas(raw)
            low, high = np.quantile(dynamic, [0.05, 0.95], axis=0)
            return cmvn(dynamic.clip(low, high)).astype(np.float32)
        return apply_steps(raw, STEPS)


def prepare(split, noise_root, output, variants):
    start = time.monotonic()
    clean = ("train-all", "train", "valid-clean")
    rows = {name: load_rows(split / f"{name}.scp") for name in clean + ("valid-noisy",)}
    ids = {name: [row[0] for row in items] for name, items in rows.items()}
    if set(map(speaker, ids["train"])) & set(map(speaker, ids["valid-clean"])):
        raise ValueError("Source split contains a speaker in training and validation")
    if ids["valid-clean"] != ids["valid-noisy"]:
        raise ValueError("Clean and noisy validation manifests differ")
    manifest = Path("../data/label/train/wav.scp")
    wavs = dict(line.split(maxsplit=1) for line in manifest.read_text().splitlines())
    if set(wavs) != set(ids["train-all"]) or set(wavs) != set(ids["train"] + ids["valid-clean"]):
        raise ValueError("Training utterances do not match the fixed split")
    metadata = json.loads((split / "split.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    extractor = AuditoryVariants()
    cached = {name: {} for name in variants}
    for partition, source in (
        ("train-all", ((utt, read_wave(FEATURE_DIR / wavs[utt]), old.shape)
                       for utt, _, old in rows["train-all"])),
        ("valid-noisy", restore_noise(rows["valid-noisy"], wavs, metadata, noise_root)),
    ):
        for utt, waveform, shape in source:
            band_power = extractor.power(waveform)
            for variant, entries in cached.items():
                if variant == "low-80":
                    feature = extractor.features_for(waveform, variant)
                else:
                    feature = extractor.from_power(band_power, variant)
                if feature.shape != shape or not np.isfinite(feature).all():
                    raise ValueError(f"{variant} shape or finiteness mismatch for {utt}")
                entries[utt, partition] = write_feature(output / variant, partition, utt, feature)
    for variant, entries in cached.items():
        for name, utterances in ids.items():
            partition = "valid-noisy" if name == "valid-noisy" else "train-all"
            write_scp(output / variant / f"{name}.scp", [entries[utt, partition] for utt in utterances])
    summary = {"variants": variants, "counts": {name: len(items) for name, items in ids.items()},
               "seconds": time.monotonic() - start}
    (output / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("exp/word-hmm-split"))
    parser.add_argument("--noise-root", type=Path, default=Path("exp/esc50-validation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", choices=VARIANTS + REFINEMENTS, nargs="+", default=VARIANTS)
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("Each variant must be listed once")
    prepare(args.split, args.noise_root, args.output, args.variants)


if __name__ == "__main__":
    main()
