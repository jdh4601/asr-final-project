"""Measure fixed speed-view PNCC decoding on clean and reconstructed noisy validation."""

# [AI 도움] OpenAI Codex로 기존 잡음 재구성과 속도별 인식기의 검증 연결을 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_speed_sc import SpeedDecoder, VIEW_WEIGHTS
from prepare_pncc_sc import restore_noise
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


def evaluate(decoder, items):
    start = time.monotonic()
    baseline = []
    candidate = []
    utterances = []
    for utt, waveform, _ in items:
        first, averaged = decoder.score(waveform, utt)
        utterances.append(utt)
        baseline.append(first)
        candidate.append(averaged)
    baseline, candidate = np.asarray(baseline), np.asarray(candidate)
    truth = [utt.split("/")[0] for utt in utterances]
    words = np.asarray(decoder.words)
    baseline_hits = words[baseline.argmax(axis=1)] == truth
    candidate_hits = words[candidate.argmax(axis=1)] == truth
    summary = {"total": len(utterances), "baseline": int(baseline_hits.sum()),
               "candidate": int(candidate_hits.sum()), "fixed": int((~baseline_hits & candidate_hits).sum()),
               "lost": int((baseline_hits & ~candidate_hits).sum()), "seconds": time.monotonic() - start}
    return summary, {"words": words, "utterances": utterances, "baseline": baseline, "candidate": candidate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    mfcc_split = Path("exp/word-hmm-split")
    wavs = dict(line.split(maxsplit=1) for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    decoder = SpeedDecoder(args.phone_model, args.word_model)
    clean = ((utt, read_wave(FEATURE_DIR / wavs[utt]), None)
             for utt, _, _ in load_rows(mfcc_split / "valid-clean.scp"))
    metadata = json.loads((mfcc_split / "split.json").read_text())
    noisy = restore_noise(load_rows(mfcc_split / "valid-noisy.scp"), wavs, metadata, Path("exp/esc50-validation"))
    summary = {"view_weights": VIEW_WEIGHTS,
               "model_bytes": args.phone_model.stat().st_size + args.word_model.stat().st_size}
    for split, items in (("valid-clean", clean), ("valid-noisy", noisy)):
        summary[split], scores = evaluate(decoder, items)
        np.savez(args.output / f"{split}.npz", **scores)
    summary.update(feature_seconds=decoder.feature_seconds, recognition_seconds=decoder.recognition_seconds,
                   total_seconds=time.monotonic() - start)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
