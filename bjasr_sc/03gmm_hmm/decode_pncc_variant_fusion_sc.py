"""Decode a WAV manifest with equally weighted PNCC and variant HMM pairs."""

# [AI 도움] OpenAI Codex로 두 PNCC 특징과 고정 가중치의 무라벨 인식기를 연결했다.
import argparse
import json
from pathlib import Path
import time

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import PNCC
from prepare_pncc_variants_sc import AuditoryVariants
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave


PAIR_WEIGHTS = (0.375, 0.125, 0.375, 0.125)


def decode(manifest_path, model_paths, output, variant):
    start = time.monotonic()
    manifest = [line.split(maxsplit=1) for line in manifest_path.read_text().splitlines()]
    if not manifest or any(len(row) != 2 for row in manifest):
        raise ValueError("Expected a nonempty WAV manifest with ID and path on each line")
    if len({row[0] for row in manifest}) != len(manifest):
        raise ValueError("Duplicate utterance IDs")
    models = [load_decoder(unit, path) for unit, path in
              zip(("phone", "word", "phone", "word"), model_paths)]
    words = models[0].words
    if any(model.words != words for model in models[1:]):
        raise ValueError("The four models must use the same ordered vocabulary")
    min_frames = max(int(model.ends.max()) for model in models) + 1
    output.mkdir(parents=True, exist_ok=False)
    standard = PNCC()
    alternative = AuditoryVariants()
    rows = []
    feature_seconds = recognition_seconds = 0.0
    for utt, path in manifest:
        begin = time.monotonic()
        signal = read_wave(FEATURE_DIR / path)
        ordinary = standard.features(signal)
        modified = alternative.features_for(signal, variant)
        feature_seconds += time.monotonic() - begin
        if min(len(ordinary), len(modified)) < min_frames:
            raise ValueError(f"Utterance {utt} has fewer than {min_frames} frames")
        begin = time.monotonic()
        feature_sets = (ordinary, ordinary, modified, modified)
        combined = sum(
            weight * standardize(model.score(features)[None, :] / len(features))[0]
            for model, features, weight in zip(models, feature_sets, PAIR_WEIGHTS)
        )
        rows.append(f"{utt} {path}\nResult = {words[combined.argmax()]}\n")
        recognition_seconds += time.monotonic() - begin

    (output / "result.txt").write_text("".join(rows))
    summary = {
        "utterances": len(manifest),
        "variant": variant,
        "models": [{"path": str(path), "bytes": path.stat().st_size, "weight": weight}
                   for path, weight in zip(model_paths, PAIR_WEIGHTS)],
        "model_bytes": sum(path.stat().st_size for path in model_paths),
        "feature_seconds": feature_seconds,
        "recognition_seconds": recognition_seconds,
        "total_seconds": time.monotonic() - start,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--variant", choices=("clipped", "delta-four"), required=True)
    parser.add_argument("--variant-phone", type=Path, required=True)
    parser.add_argument("--variant-word", type=Path, required=True)
    parser.add_argument("--wav-scp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = (args.phone_model, args.word_model, args.variant_phone, args.variant_word)
    decode(args.wav_scp, models, args.output, args.variant)


if __name__ == "__main__":
    main()
