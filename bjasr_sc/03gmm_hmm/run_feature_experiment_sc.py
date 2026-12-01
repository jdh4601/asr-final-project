"""Train and test the course HMM recognizer on post-processed MFCC features.

Reads the MFCC files made by ../01compute_features (01_compute_mfcc_kr_sc.py),
applies feature_postprocess_sc steps (e.g. cmvn, delta2), then runs
flat start -> 1-mixture training -> (optional) 2-mixture training -> recognition -> scoring.
Everything is written under exp/feature-experiments/<name>/; original files are not changed.

Example (run inside bjasr_sc/03gmm_hmm after 00_make_label_kr.py):
    python3 run_feature_experiment_sc.py --name cmvn --steps cmvn --workers 4
"""

# [AI 도움] Claude(Anthropic)로 초안 작성. 이주은이 검토·실험함.
# 학습 통계 병렬 계산(accumulate_shard, merge_shard)은 팀원이 작성한 03_train_parallel_sc.py를 그대로 불러 쓴다.
import argparse
import importlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from hmmfunc import MonoPhoneHMM
from feature_postprocess_sc import STEPS, apply_steps

parallel = importlib.import_module("03_train_parallel_sc")

FEAT_ROOT = Path("../01compute_features/mfcc")
LABEL_DIR = Path("exp/data/train")
LEXICON = Path("sc35.dic")
TEST_LABEL = Path("../data/label/test/test_label.txt")
NUM_STATES, PROB_LOOP = 3, 0.7  # same as 01_make_proto_kr.py


def read_feats_scp(split):
    """Return [(utt, path, frames, dims)]. Absolute paths from another machine are re-rooted."""
    scp = FEAT_ROOT / split / "feats.scp"
    entries = []
    for line in scp.read_text().splitlines():
        utt, path, frames, dims = line.split()
        p = Path(path)
        if not p.exists():
            # feats.scp stores absolute paths; fall back to the same file under this checkout.
            p = FEAT_ROOT / split / (utt + ".bin")
        entries.append((utt, p, int(frames), int(dims)))
    return entries


def process_split(split, steps, out_dir):
    """Write post-processed features and a feats.scp in the original format."""
    target = out_dir / "feats" / split
    lines = []
    for utt, path, frames, dims in read_feats_scp(split):
        feat = np.fromfile(path, dtype=np.float32).reshape(frames, dims)
        new = apply_steps(feat, steps)
        dst = target / (utt + ".bin")
        dst.parent.mkdir(parents=True, exist_ok=True)
        new.tofile(dst)
        lines.append(f"{utt} {dst.resolve()} {new.shape[0]} {new.shape[1]}")
    (target / "feats.scp").write_text("\n".join(lines) + "\n")
    return [line.split() for line in lines]


def read_phone_list():
    return [
        line.split()[0] for line in (LABEL_DIR / "phone_list").read_text().splitlines()
    ]


def read_lexicon(phone_list, path):
    """Same as 06_recognize_kr_sc.py with insert_sil=True."""
    lexicon = []
    for line in Path(path).read_text().splitlines():
        word, *phones = line.split()
        phones = [phone_list[0]] + phones + [phone_list[0]]
        lexicon.append(
            {
                "word": word,
                "pron": phones,
                "int": [phone_list.index(ph) for ph in phones],
            }
        )
    return lexicon


def recognize_shard(hmm_file, items, lexicon):
    hmm = MonoPhoneHMM()
    hmm.load_hmm(hmm_file)
    out = []
    for utt, path, frames, dims in items:
        feat = np.fromfile(path, dtype=np.float32).reshape(int(frames), int(dims))
        word, _ = hmm.recognize(feat, lexicon)
        out.append((utt, path, word))
    return out


def score(result_lines):
    labels = dict(line.split() for line in TEST_LABEL.read_text().splitlines())
    hits = sum(labels.get(utt) == word for utt, _, word in result_lines)
    return hits, len(result_lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="experiment folder name")
    parser.add_argument(
        "--steps", default="", help="comma list from: " + ", ".join(STEPS)
    )
    parser.add_argument(
        "--mixtures", default="1,2", help="which models to evaluate: 1, 2 or 1,2"
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--lexicon", default="sc35.dic", help="pronunciation dictionary file"
    )
    parser.add_argument(
        "--labels",
        default="exp/data/train/text_int",
        help="training label file (text_int format)",
    )
    args = parser.parse_args()
    steps = [s for s in args.steps.split(",") if s]
    evaluate = sorted(int(m) for m in args.mixtures.split(","))
    out_dir = Path("exp/feature-experiments") / args.name
    out_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "name": args.name,
        "steps": steps,
        "iterations": args.iterations,
        "results": {},
    }
    t0 = time.monotonic()

    # 1) features
    train = process_split("train", steps, out_dir)
    test = process_split("test", steps, out_dir)
    dims = int(train[0][3])
    summary["dims"] = dims
    summary["feature_seconds"] = round(time.monotonic() - t0, 2)
    print(
        f'features: steps={steps or ["none"]}, dims={dims}, '
        f"{len(train)} train / {len(test)} test",
        flush=True,
    )

    # 2) flat start (same as 01_make_proto_kr.py + 02_init_hmm_kr.py, with the new dimension)
    all_train = np.concatenate(
        [np.fromfile(p, dtype=np.float32).reshape(int(f), dims) for _, p, f, _ in train]
    ).astype(np.float64)
    phone_list = read_phone_list()
    hmm = MonoPhoneHMM()
    hmm.make_proto(phone_list, NUM_STATES, PROB_LOOP, dims)
    hmm.flat_init(all_train.mean(axis=0), all_train.var(axis=0))

    labels = {}
    for line in Path(args.labels).read_text().splitlines():
        utt, *phones = line.split()
        labels[utt] = np.asarray(phones, dtype=np.int64)
    utterances = [(p, int(f), labels[u]) for u, p, f, _ in train]
    workers = min(args.workers, len(utterances))
    shards = [utterances[i::workers] for i in range(workers)]
    lexicon = read_lexicon(phone_list, args.lexicon)
    test_shards = [test[i::workers] for i in range(workers)]

    # 3) training (parallel E-step from 03_train_parallel_sc.py) and 4) recognition
    t1 = time.monotonic()
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for mixtures in (1, 2, 4, 8):
            if mixtures > max(evaluate):
                break
            if mixtures > 1:
                hmm.mixup()
            model_dir = out_dir / f"model_{NUM_STATES}state_{mixtures}mix"
            model_dir.mkdir()
            parallel.save_checkpoint(hmm, model_dir / "0.hmm")
            for it in range(1, args.iterations + 1):
                results = list(
                    pool.map(parallel.accumulate_shard, repeat(hmm, workers), shards)
                )
                hmm.reset_accumulators()
                ll = 0.0
                for pdf_stats, trans_stats, shard_ll in results:
                    parallel.merge_shard(hmm, pdf_stats, trans_stats)
                    ll += shard_ll
                hmm.update_parameters()
                hmm.pdf_accumulators = hmm.trans_accumulators = None
                parallel.save_checkpoint(hmm, model_dir / f"{it}.hmm")
                print(
                    f"{mixtures}mix {it}/{args.iterations}: avg log likelihood "
                    f"{ll / len(utterances):.3f}",
                    flush=True,
                )

            if mixtures in evaluate:
                final = model_dir / f"{args.iterations}.hmm"
                t2 = time.monotonic()
                parts = pool.map(
                    recognize_shard,
                    repeat(str(final), workers),
                    test_shards,
                    repeat(lexicon, workers),
                )
                order = {u: i for i, (u, *_) in enumerate(test)}
                lines = sorted(
                    (r for part in parts for r in part), key=lambda r: order[r[0]]
                )
                rec_seconds = time.monotonic() - t2
                result_dir = out_dir / f"{mixtures}mix" / "exp" / "data" / "test"
                result_dir.mkdir(parents=True)
                with open(result_dir / "result.txt", "w") as f:
                    for utt, path, word in lines:
                        f.write(f"{utt} {path}\nResult = {word}\n")
                hits, total = score(lines)
                summary["results"][f"{mixtures}mix"] = {
                    "hits": hits,
                    "total": total,
                    "accuracy": round(100.0 * hits / total, 2),
                    "model_bytes": final.stat().st_size,
                    "recognition_seconds": round(rec_seconds, 2),
                    "model": str(final),
                }
                print(
                    f"== {args.name} {mixtures}mix: {hits}/{total} = "
                    f"{100.0 * hits / total:.2f}%  model {final.stat().st_size} B",
                    flush=True,
                )
    summary["total_seconds"] = round(time.monotonic() - t0, 2)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
