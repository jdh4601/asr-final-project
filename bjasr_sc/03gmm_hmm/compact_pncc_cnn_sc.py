"""Train a compact time CNN on PNCC sequences or decode WAVs with PNCC HMMs."""

# [AI 도움] OpenAI Codex로 NumPy 합성곱, 역전파, 점수 결합을 구현했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import PNCC
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


FRAMES = 48
CHANNELS = 64
GROUPS = 4
EPOCHS = 55
BATCH = 32
SEED = 42


def speech_window(features):
    """Leave context around the central PNCC C0 mass."""
    c0 = features[:, 0]
    mass = np.maximum(c0 - np.quantile(c0, 0.35), 0).cumsum()
    last = len(c0) - 1
    if mass[-1] == 0:
        return 0, last
    center = int(np.searchsorted(mass, mass[-1] * 0.5))
    lower, upper = np.searchsorted(mass, mass[-1] * np.array([0.05, 0.95]))
    margin = len(c0) * 0.08
    half_minimum = len(c0) * 0.20
    return max(0, min(lower - margin, center - half_minimum)), min(
        last, max(upper + margin, center + half_minimum)
    )


def resample(features, aligned=False):
    left, right = speech_window(features) if aligned else (0, len(features) - 1)
    points = np.linspace(left, right, FRAMES)
    lower = points.astype(int)
    upper = np.minimum(lower + 1, len(features) - 1)
    fraction = (points - lower)[:, None]
    return (features[lower] * (1 - fraction) + features[upper] * fraction).astype(np.float32)


def conv(x, w, b, dilation):
    radius = w.shape[0] // 2 * dilation
    padded = np.pad(x, ((0, 0), (radius, radius), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=1)
    windows = windows[..., ::dilation].swapaxes(-2, -1)
    columns = windows.reshape(-1, w.shape[0] * w.shape[1])
    output = np.dot(columns, w.reshape(-1, len(b))) + b
    return output.reshape(*x.shape[:2], len(b)), columns


def conv_grad(gradient, columns, w, dilation, input_grad=True):
    flat = gradient.reshape(-1, gradient.shape[-1])
    kernel = np.dot(columns.T, flat).reshape(w.shape)
    bias = flat.sum(axis=0)
    if not input_grad:
        return kernel, bias, None
    batch, frames, _ = gradient.shape
    back = np.dot(flat, w.reshape(-1, w.shape[-1]).T).reshape(batch, frames, *w.shape[:2])
    radius = w.shape[0] // 2 * dilation
    padded = np.zeros((batch, frames + 2 * radius, w.shape[1]), dtype=back.dtype)
    for offset in range(w.shape[0]):
        begin = offset * dilation
        padded[:, begin:begin + frames] += back[:, :, offset]
    return kernel, bias, padded[:, radius:radius + frames]


def cnn(x, params):
    first, first_columns = conv(x, params["w1"], params["b1"], dilation=1)
    second, second_columns = conv(np.maximum(first, 0), params["w2"], params["b2"], dilation=2)
    segments = np.maximum(second, 0).reshape(len(x), GROUPS, FRAMES // GROUPS, CHANNELS)
    pooled = np.concatenate((segments.mean(axis=2), segments.max(axis=2)), axis=2).reshape(len(x), -1)
    logits = np.dot(pooled, params["w3"]) + params["b3"]
    return logits, (first, first_columns, second, second_columns, segments, pooled)


def gradients(logit_grad, context, params):
    first, first_columns, second, second_columns, segments, pooled = context
    w3 = np.dot(pooled.T, logit_grad)
    b3 = logit_grad.sum(axis=0)
    pooled_grad = np.dot(logit_grad, params["w3"].T).reshape(len(first), GROUPS, 2 * CHANNELS)
    means, maxima = np.split(pooled_grad, 2, axis=2)
    winners = segments.argmax(axis=2)
    is_winner = np.arange(FRAMES // GROUPS)[None, None, :, None] == winners[:, :, None, :]
    segment_grad = means[:, :, None, :] / (FRAMES // GROUPS) + is_winner * maxima[:, :, None, :]
    second_grad = segment_grad.reshape(second.shape) * (second > 0)
    w2, b2, first_grad = conv_grad(second_grad, second_columns, params["w2"], dilation=2)
    w1, b1, _ = conv_grad(first_grad * (first > 0), first_columns, params["w1"], dilation=1,
                          input_grad=False)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}


def augment(x, rng):
    size = len(x)
    indices = np.arange(FRAMES)
    scale = rng.uniform(0.9, 1.1, (size, 1))
    shift = rng.uniform(-4, 4, (size, 1))
    center = (FRAMES - 1) / 2
    positions = np.clip((indices - center) * scale + center + shift, 0, FRAMES - 1)
    lower = positions.astype(int)
    upper = np.minimum(lower + 1, FRAMES - 1)
    fraction = (positions - lower).astype(np.float32)[..., None]
    samples = np.arange(size)[:, None]
    x = x[samples, lower] * (1 - fraction) + x[samples, upper] * fraction
    # Remove a short random time block in half of the training examples.
    start = rng.integers(0, FRAMES - 4, (size, 1))
    width = 4 * rng.integers(0, 2, (size, 1))
    x *= ~((indices >= start) & (indices < start + width))[..., None]
    return x + 0.04 * rng.standard_normal(x.shape, dtype=np.float32)


def parameters(rng, classes):
    params = {}
    for layer, shape in enumerate(((5, 39, CHANNELS), (5, CHANNELS, CHANNELS),
                                   (2 * GROUPS * CHANNELS, classes)), 1):
        params[f"w{layer}"] = rng.standard_normal(shape, dtype=np.float32) * np.sqrt(
            2 / np.prod(shape[:-1]), dtype=np.float32
        )
        params[f"b{layer}"] = np.zeros(shape[-1], dtype=np.float32)
    return params


def train(args):
    start = time.monotonic()
    rows = load_rows(args.features_scp)
    words = np.array([line.split()[0] for line in Path("sc35.dic").read_text().splitlines()])
    word_index = {word: i for i, word in enumerate(words)}
    y = np.array([word_index[utt.split("/")[0]] for utt, _, _ in rows])
    x = np.array([resample(features, args.aligned) for _, _, features in rows])
    rng = np.random.default_rng(SEED)
    params = parameters(rng, len(words))
    first_moment = {key: np.zeros_like(val) for key, val in params.items()}
    second_moment = {key: np.zeros_like(val) for key, val in params.items()}
    step = 0
    for epoch in range(EPOCHS):
        epoch_loss = 0
        lr = 0.001 * (0.15 + 0.85 * (1 + np.cos(np.pi * epoch / EPOCHS)) / 2)
        permutation = rng.permutation(len(x))
        for begin in range(0, len(x), BATCH):
            indices = permutation[begin:begin + BATCH]
            batch = x[indices]
            if args.augmented:
                batch = augment(batch, rng)
            logits, context = cnn(batch, params)
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            row = np.arange(len(batch))
            epoch_loss += -np.log(np.maximum(probs[row, y[indices]], 1e-30)).sum()
            probs[row, y[indices]] -= 1
            grads = gradients(probs / len(batch), context, params)
            step += 1
            for key, value in params.items():
                grad = grads[key]
                m, v = first_moment[key], second_moment[key]
                m *= 0.9
                m += 0.1 * grad
                v *= 0.999
                v += 0.001 * grad ** 2
                value *= 1 - lr * 0.01
                value -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if not np.isfinite(epoch_loss):
            raise ValueError("Non-finite training loss")
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{EPOCHS}: loss {epoch_loss / len(x):.4f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.output / "model.npz"
    np.savez(model, words=words, aligned=args.aligned, **params)
    summary = {"seconds": time.monotonic() - start, "training_examples": len(x),
               "epochs": EPOCHS, "augmented": args.augmented, "aligned": args.aligned,
               "model_bytes": model.stat().st_size}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def hmm_score_matrix(scores):
    return standardize(scores["scores"] / scores["lengths"][:, None])


def validate(args):
    start = time.monotonic()
    rows = load_rows(args.features_scp)
    with np.load(args.model) as data, np.load(args.phone_scores) as phone, np.load(args.word_scores) as word:
        words = data["words"]
        utterances = np.array([utt for utt, _, _ in rows])
        for scores in phone, word:
            np.testing.assert_array_equal(scores["words"], words)
            np.testing.assert_array_equal(scores["utterances"], utterances)
        base = 0.75 * hmm_score_matrix(phone) + 0.25 * hmm_score_matrix(word)
        aligned = bool(data.get("aligned", False))
        features = np.array([resample(features, aligned) for _, _, features in rows])
        scores = np.concatenate([cnn(chunk, data)[0] for chunk in np.array_split(features, 7)])
    truth = np.array([utt.split("/")[0] for utt in utterances])
    normalized = standardize(scores)
    base_correct = words[base.argmax(axis=1)] == truth
    summary = {}
    for weight in (0, 0.25, 0.5, 1):
        correct = words[((1 - weight) * base + weight * normalized).argmax(axis=1)] == truth
        summary[str(weight)] = {"hits": int(correct.sum()), "fixed": int((correct & ~base_correct).sum()),
                                "lost": int((~correct & base_correct).sum())}
    summary["seconds"] = time.monotonic() - start
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(args.output / "scores.npz", words=words, utterances=utterances, scores=scores)
    print(summary)


def decode(args):
    start = time.monotonic()
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    required = max(phone.ends.max(), word.ends.max()) + 1
    extractor = PNCC()
    rows = [r.split(maxsplit=1) for r in args.wav_scp.read_text().splitlines()]
    if not rows or any(len(row) != 2 for row in rows) or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty WAV manifest with unique utterance IDs")
    with np.load(args.model) as data:
        words = data["words"]
        aligned = bool(data.get("aligned", False))
        params = {key: data[key] for key in ("w1", "b1", "w2", "b2", "w3", "b3")}
    np.testing.assert_array_equal(words, phone.words)
    np.testing.assert_array_equal(words, word.words)
    result = []
    for utterance, path in rows:
        features = extractor.features(read_wave(FEATURE_DIR / path))
        if len(features) < required:
            raise ValueError(f"Too few features: {utterance}")
        phone_score = standardize(phone.score(features)[None, :] / len(features))
        word_score = standardize(word.score(features)[None, :] / len(features))
        cnn_score = standardize(cnn(resample(features, aligned)[None], params)[0])
        score = (1 - args.weight) * (0.75 * phone_score + 0.25 * word_score) + args.weight * cnn_score
        result.append(f"{utterance} {path}\nResult = {words[score.argmax()]}\n")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.txt").write_text("".join(result))
    summary = {"seconds": time.monotonic() - start, "utterances": len(result), "weight": args.weight,
               "model_bytes": sum(p.stat().st_size for p in (args.model, args.phone_model, args.word_model))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    train_parser = modes.add_parser("train")
    train_parser.add_argument("--features-scp", type=Path, required=True)
    train_parser.add_argument("--augmented", action="store_true")
    train_parser.add_argument("--aligned", action="store_true")
    train_parser.set_defaults(run=train)
    valid_parser = modes.add_parser("validate")
    valid_parser.add_argument("--features-scp", type=Path, required=True)
    valid_parser.add_argument("--model", type=Path, required=True)
    valid_parser.add_argument("--phone-scores", type=Path, required=True)
    valid_parser.add_argument("--word-scores", type=Path, required=True)
    valid_parser.set_defaults(run=validate)
    decode_parser = modes.add_parser("decode")
    decode_parser.add_argument("--model", type=Path, required=True)
    decode_parser.add_argument("--phone-model", type=Path, required=True)
    decode_parser.add_argument("--word-model", type=Path, required=True)
    decode_parser.add_argument("--weight", type=float, choices=(0.25, 0.5), required=True)
    decode_parser.add_argument("--wav-scp", type=Path, required=True)
    decode_parser.set_defaults(run=decode)
    for mode in (train_parser, valid_parser, decode_parser):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
