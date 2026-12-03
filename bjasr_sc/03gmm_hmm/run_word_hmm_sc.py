"""Train or evaluate the phoneme and whole-word HMMs, one worker per run."""

# [AI 도움] OpenAI Codex로 단어 HMM의 균등 초기화와 비교 실행기를 작성했다.
import argparse
import importlib
import json
from pathlib import Path
import time

import numpy as np

import run_feature_experiment_sc as experiment
from hmmfunc import MonoPhoneHMM
from prepare_word_hmm_sc import STEPS
from word_hmm_math_sc import Decoder, train_iteration

save_checkpoint = importlib.import_module("03_train_parallel_sc").save_checkpoint


def load_rows(path):
    result = []
    for row in path.read_text().splitlines():
        entry, frames, dims = row.rsplit(maxsplit=2)
        utt, source = entry.split(maxsplit=1)
        data = np.fromfile(source, dtype=np.float32).reshape(int(frames), int(dims)).astype(float)
        result.append((utt, source, data))
    if not result or len({utt for utt, _, _ in result}) != len(result):
        raise ValueError(f"No entries or duplicate IDs: {path}")
    return result


def word_labels():
    return [row.split()[0] for row in experiment.LEXICON.read_text().splitlines()]


def model_and_lexicon(unit, states):
    hmm = MonoPhoneHMM()
    if unit == "word":
        words = word_labels()
        hmm.make_proto(words, states, 0.85, 39)
        lexicon = [{"word": word, "int": [index]} for index, word in enumerate(words)]
    else:
        phones = experiment.read_phone_list()
        hmm.make_proto(phones, 3, 0.7, 39)
        lexicon = experiment.read_lexicon(phones, experiment.LEXICON)
    return hmm, lexicon


def training_labels(unit, lexicon):
    if unit == "word":
        return {entry["word"]: entry["int"] for entry in lexicon}
    return {
        parts[0]: [int(index) for index in parts[1:]]
        for parts in (row.split() for row in (experiment.LABEL_DIR / "text_int").read_text().splitlines())
    }


def initialize_word(hmm, utterances):
    segments = [[[] for _ in range(hmm.num_states)] for _ in hmm.phones]
    for features, (word,) in utterances:
        if len(features) < hmm.num_states:
            raise ValueError("Each word must have at least one frame per state")
        for state, chunk in enumerate(np.array_split(features, hmm.num_states)):
            segments[word][state].append(chunk)
    for unit, states in enumerate(segments):
        for state, chunks in enumerate(states):
            frames = np.concatenate(chunks)
            variance = np.maximum(frames.var(axis=0), hmm.MINVAR)
            hmm.pdf[unit][state][0].update(mu=frames.mean(axis=0), var=variance, gConst=hmm.calc_gconst(variance))


def train(args, hmm, lexicon):
    rows = load_rows(args.train_scp)
    labels = training_labels(args.unit, lexicon)
    utterances = [(data, labels[utt.split("/")[0] if args.unit == "word" else utt]) for utt, _, data in rows]
    if args.model:
        expected = hmm.phones, hmm.num_states, hmm.num_dims
        hmm.load_hmm(args.model)
        if (hmm.phones, hmm.num_states, hmm.num_dims) != expected:
            raise ValueError("Initial model differs from the requested vocabulary or topology")
        if hmm.num_mixture > args.mixtures:
            raise ValueError("Initial model contains more mixtures than requested")
        start_mixture = hmm.num_mixture * 2
    else:
        if args.unit == "word":
            initialize_word(hmm, utterances)
        else:
            frames = np.concatenate([data for _, _, data in rows])
            hmm.flat_init(frames.mean(axis=0), frames.var(axis=0))
        start_mixture = 1
    for mix in (1, 2, 4, 8):
        if not start_mixture <= mix <= args.mixtures:
            continue
        if mix > 1:
            hmm.mixup()
        for iteration in range(1, args.iterations + 1):
            ll = train_iteration(hmm, utterances)
            print(f"{args.unit} {mix}mix {iteration}/{args.iterations}: {ll:.6f}", flush=True)
        save_checkpoint(hmm, args.output / f"{mix}mix.hmm")
    return len(rows)


def evaluate(hmm, lexicon, rows, directory, split, public):
    decoder = Decoder(hmm, lexicon)
    start = time.monotonic()
    scores = np.asarray([decoder.score(features) for _, _, features in rows])
    ranking = np.argsort(-scores, axis=1, kind="stable")
    predictions = [(utt, path, decoder.words[order[0]]) for (utt, path, _), order in zip(rows, ranking)]
    directory.mkdir()
    (directory / "result.txt").write_text("".join(f"{utt} {path}\nResult = {word}\n" for utt, path, word in predictions))
    np.savez(directory / "scores.npz", utterances=np.array([row[0] for row in rows]),
             words=np.array(decoder.words), scores=scores, lengths=np.array([len(row[2]) for row in rows]))
    seconds = time.monotonic() - start
    if public:
        truth = dict(row.split() for row in experiment.TEST_LABEL.read_text().splitlines())
        if set(truth) != {row[0] for row in rows}:
            raise ValueError("Public predictions and labels have different utterance IDs")
    else:
        truth = {row[0]: row[0].split("/")[0] for row in rows}
    hits = sum(word == truth[utt] for utt, _, word in predictions)
    top3 = sum(truth[row[0]] in [decoder.words[index] for index in order[:3]]
               for row, order in zip(rows, ranking))
    summary = {"hits": hits, "total": len(rows), "top3": top3, "seconds": round(seconds, 2)}
    print(f"{split}: {hits}/{len(rows)}, top-3 {top3}/{len(rows)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", choices=("phone", "word"), required=True)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--mixtures", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--train-scp", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.train_scp and not (args.model and (args.validation or args.public)):
        parser.error("Specify training data, or specify a model and evaluation set")
    if args.states < 2 or args.iterations < 1:
        parser.error("States and iterations must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    hmm, lexicon = model_and_lexicon(args.unit, args.states)
    if args.train_scp:
        trained = train(args, hmm, lexicon)
        model_path = args.output / f"{args.mixtures}mix.hmm"
        if not model_path.exists() and args.model:
            model_path = args.model
    else:
        trained = 0
        model_path = args.model
        hmm.load_hmm(model_path)
    train_seconds = time.monotonic() - start
    summary = {"trained": trained, "states": hmm.num_states, "mixtures": hmm.num_mixture,
               "model": str(model_path), "model_bytes": model_path.stat().st_size,
               "train_seconds": round(train_seconds, 2), "evaluations": {}}
    if args.validation:
        for split in ("valid-clean", "valid-noisy"):
            rows = load_rows(args.validation / f"{split}.scp")
            summary["evaluations"][split] = evaluate(hmm, lexicon, rows, args.output / split, split, False)
    if args.public:
        experiment.process_split("test", STEPS, args.output)
        rows = load_rows(args.output / "feats/test/feats.scp")
        summary["evaluations"]["public"] = evaluate(hmm, lexicon, rows, args.output / "public", "public", True)
    summary["total_seconds"] = round(time.monotonic() - start, 2)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
