"""Measure low-energy spectral subtraction with a saved or retrained HMM."""

# [AI 도움] OpenAI Codex로 파워 스펙트럼 차감과 비교 실행기를 작성했다.
import argparse
import importlib
import json
import multiprocessing
import sys
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import repeat
from pathlib import Path

import numpy as np

import run_feature_experiment_sc as experiment
from feature_postprocess_sc import apply_steps

FEATURE_DIR = Path(__file__).resolve().parent.parent / "01compute_features"
STEPS = ("delta2", "cmvn")


def subtract_power(power, low_fraction, strength, floor):
    """Estimate noise per bin from frames with the lowest total power."""
    count = max(1, round(low_fraction * len(power)))
    quiet_frames = np.argsort(power.sum(axis=1), kind="stable")[:count]
    noise = np.median(power[quiet_frames], axis=0)
    return np.maximum(power - strength * noise, floor * power)


def compensated_mfcc(extractor, waveform, strength, floor, low_fraction):
    starts = range(0, len(waveform) - extractor.frame_size + 1, extractor.frame_shift)
    frames = [extractor.ExtractWindow(waveform, start, len(waveform)) for start in starts]
    if not frames:
        raise ValueError("WAV is shorter than one MFCC frame")
    windows, log_power = zip(*frames)
    spectrum = np.fft.fft(windows, n=extractor.fft_size, axis=1)
    power = np.abs(spectrum[:, :extractor.fft_size // 2 + 1]) ** 2
    clean_power = subtract_power(power, low_fraction, strength, floor)
    mel = clean_power @ extractor.mel_filter_bank.T
    mfcc = (np.log(np.maximum(mel, 0.1)) @ extractor.dct_matrix.T) * extractor.lifter
    mfcc[:, 0] = log_power  # Preserve the original waveform energy term.
    return mfcc


def process_compensated_split(split, steps, output, *, args):
    sys.path.insert(0, str(FEATURE_DIR))
    extractor = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    np.random.seed(0)
    target = output / "feats" / split
    lines = []
    scp = FEATURE_DIR / "../data/label" / split / "wav.scp"
    for row in scp.read_text().splitlines():
        utt, relative_path = row.split(maxsplit=1)
        path = FEATURE_DIR / relative_path
        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
            waveform = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        mfcc = compensated_mfcc(extractor, waveform, args.strength, args.floor, args.low_fraction)
        features = apply_steps(mfcc, steps)
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite features after spectral subtraction: {path}")
        destination = target / (utt + ".bin")
        destination.parent.mkdir(parents=True, exist_ok=True)
        features.tofile(destination)
        lines.append([utt, str(destination.resolve()), str(features.shape[0]), str(features.shape[1])])
    (target / "feats.scp").write_text("".join(" ".join(entry) + "\n" for entry in lines))
    return lines


def evaluate_saved_model(args, output):
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    test = process_compensated_split("test", STEPS, output, args=args)
    features_ready = time.monotonic()
    lexicon = experiment.read_lexicon(experiment.read_phone_list(), experiment.LEXICON)
    workers = min(args.workers, len(test))
    shards = [test[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = pool.map(experiment.recognize_shard, repeat(str(args.model)), shards, repeat(lexicon))
        order = {entry[0]: index for index, entry in enumerate(test)}
        results = sorted((entry for part in parts for entry in part), key=lambda entry: order[entry[0]])
    prediction_ready = time.monotonic()
    result = output / "exp/data/test/result.txt"
    result.parent.mkdir(parents=True)
    result.write_text("".join(f"{utt} {path}\nResult = {word}\n" for utt, path, word in results))
    hits, total = experiment.score(results)
    summary = {
        "hits": hits, "total": total, "accuracy": round(100 * hits / total, 2),
        "model": str(args.model), "model_bytes": args.model.stat().st_size,
        "feature_seconds": round(features_ready - start, 2),
        "recognition_seconds": round(prediction_ready - features_ready, 2),
        "total_seconds": round(time.monotonic() - start, 2),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{hits}/{total} = {summary['accuracy']:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", type=Path, help="fixed 39-dimensional model for test-only processing")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mixtures", choices=["1", "2", "4", "8"], default="4")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--floor", type=float, default=0.1)
    parser.add_argument("--low-fraction", type=float, default=0.15)
    args = parser.parse_args()
    if args.workers < 1 or args.iterations < 1:
        parser.error("workers and iterations must be positive")
    if not (np.isfinite(args.strength) and args.strength >= 0 and 0 < args.floor <= 1 and 0 < args.low_fraction <= 1):
        parser.error("invalid spectral subtraction parameters")
    output = Path("exp/feature-experiments") / args.name
    if args.model:
        evaluate_saved_model(args, output)
    else:
        experiment.process_split = partial(process_compensated_split, args=args)
        sys.argv[1:] = [
            "--name", args.name, "--steps", ",".join(STEPS), "--workers", str(args.workers),
            "--mixtures", args.mixtures, "--iterations", str(args.iterations),
        ]
        experiment.main()
    (output / "spectral-subtraction.json").write_text(
        json.dumps({
            "strength": args.strength, "floor": args.floor, "low_fraction": args.low_fraction,
            "application": "test" if args.model else "train,test",
        }, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
