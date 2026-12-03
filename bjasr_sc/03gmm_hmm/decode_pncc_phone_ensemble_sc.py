"""Compare PNCC phoneme models trained on different perturbations."""

# [AI 도움] OpenAI Codex로 기존 PNCC 인식기의 음소 모델 점수를 가중합했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_forward_sc import extract_rows
from decode_word_hmm_fusion_sc import load_decoder
from rerank_word_hmm_sc import standardize


# Each tuple lists clean, noise, speed and whole-word model weights.
WEIGHTS = {
    "clean": (0.75, 0, 0, 0.25),
    "noise": (0, 0.75, 0, 0.25),
    "speed": (0, 0, 0.75, 0.25),
    "equal": (0, 0.375, 0.375, 0.25),
    "noise-major": (0, 0.50, 0.25, 0.25),
    "speed-major": (0, 0.25, 0.50, 0.25),
    "clean-share": (0.1875, 0.28125, 0.28125, 0.25),
}


def validation(paths):
    arrays = [np.load(path, allow_pickle=False) for path in paths]
    reference = arrays[0]
    for array in arrays[1:]:
        for key in ("utterances", "words", "lengths"):
            if not np.array_equal(reference[key], array[key]):
                raise ValueError(f"Incompatible validation arrays: {key}")
    scores = [standardize(a["scores"] / a["lengths"][:, None]) for a in arrays]
    labels = np.array([utt.split("/")[0] for utt in reference["utterances"]])
    words = reference["words"]
    return {mode: int((words[sum(w * s for w, s in zip(weights, scores)).argmax(axis=1)] == labels).sum())
            for mode, weights in WEIGHTS.items()}


def decode(args):
    start = time.monotonic()
    weights = WEIGHTS[args.mode]
    requested = (args.clean_phone_model, args.noise_phone_model, args.speed_phone_model, args.word_model)
    units = ("phone", "phone", "phone", "word")
    weighted_paths = [(w, unit, model) for w, unit, model in zip(weights, units, requested) if w]
    if any(model is None for _, _, model in weighted_paths):
        raise ValueError("Missing model with a nonzero weight")
    decoders = [(w, load_decoder(unit, model)) for w, unit, model in weighted_paths]
    words = decoders[0][1].words
    if any(decoder.words != words for _, decoder in decoders):
        raise ValueError("Incompatible vocabularies")
    required_frames = max(int(decoder.ends.max()) for _, decoder in decoders) + 1
    predictions = {}
    recognition_seconds = 0.0
    for utt, path, features in extract_rows(args.wav_scp):
        if utt in predictions or len(features) < required_frames:
            raise ValueError(f"Duplicate ID or insufficient frames: {utt}")
        begin = time.monotonic()
        scores = sum(weight * standardize(decoder.score(features)[None, :] / len(features))[0]
                     for weight, decoder in decoders)
        predictions[utt] = f"{utt} {path}\nResult = {words[int(scores.argmax())]}\n"
        recognition_seconds += time.monotonic() - begin
    if not predictions:
        raise ValueError("Empty input")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.txt").write_text("".join(predictions.values()))
    models = {str(model): model.stat().st_size for _, _, model in weighted_paths}
    summary = {"mode": args.mode, "weights": weights, "utterances": len(predictions),
               "models": models, "model_bytes": sum(models.values()),
               "recognition_seconds": recognition_seconds, "total_seconds": time.monotonic() - start}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("scores", nargs=4, type=Path,
                          help="Clean/noise/speed phoneme and whole-word scores, in that order")
    predict = commands.add_parser("decode")
    predict.add_argument("--clean-phone-model", type=Path)
    predict.add_argument("--noise-phone-model", type=Path)
    predict.add_argument("--speed-phone-model", type=Path)
    predict.add_argument("--word-model", type=Path, required=True)
    predict.add_argument("--wav-scp", type=Path, required=True)
    predict.add_argument("--mode", choices=WEIGHTS, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        print(json.dumps(validation(args.scores), indent=2))
    else:
        decode(args)


if __name__ == "__main__":
    main()
