"""Run the four full-panel conditions locally and save aggregate statistics only."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np

from build_features import CORPORA, WIDTHS, outside

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import channel
import fastcert
import independent
import panel

NAMES = ("correct_member", "empty_nonmember", "wrong_singleton_member",
         "wrong_singleton_nonmember", "empty_member", "ambiguous_member",
         "ambiguous_nonmember", "unresolved_member", "unresolved_nonmember")


def observations(vectors, centroids, corpus, n, group, roll):
    """Simulate a single complete trial panel. Keep calibration outsiders disjoint."""
    ids = np.r_[0:8, 16:24] if group == 0 else np.arange(16)
    people, left, right = (a[:n] for a in channel.samples(corpus, group, roll))
    E = vectors[ids[:, None], people, left]
    T = vectors[ids[:, None], people, right]
    C = centroids[ids, :64]
    raw = np.round(E @ T.transpose(0, 2, 1), 5)
    obs, aux = channel.service(E, T, C, 20)
    channel.validate_top(E, T, C, aux, 20)
    independent.verify_service(raw, obs, aux, 20)
    return raw[:8], np.round(obs, 1)


def measures(events):
    """Count one event for each service, keeping uncertainty separate."""
    if len(events) != 16:
        raise ValueError("Expected eight member and eight nonmember decisions")
    totals = np.zeros(len(NAMES), dtype=np.int64)
    for j, (state, items) in enumerate(events):
        outside = int(j >= 8)
        if state == "unique":
            idx = 3 if outside else (0 if items == [j] else 2)
        elif state == "empty":
            idx = 1 if outside else 4
        elif state in ("ambiguous", "unresolved"):
            idx = (5 if state == "ambiguous" else 7) + outside
        else:
            raise ValueError("Unknown decision")
        totals[idx] += 1
    return totals


def readout(status):
    return measures([(row["state"], row["compatible"]) for row in panel.decisions(status)])


def infer(X, Y):
    result = fastcert.batch(X, Y, 0.1)
    independent.verify(X, Y, 0.1, 0.0, *(result[k] for k in panel.FIELDS))
    if np.any(np.diag(result["status"]) < 0):
        raise ArithmeticError("A known member was excluded. Check numerical and channel assumptions.")
    scores, mask = panel.rankings(X, Y)
    scores["Absolute"] = -result["residual"]
    return result["status"], scores, mask


def utility(vectors, centroids):
    # First 16 heads only. The final eight were reserved for calibration.
    Q = vectors[:16, 8:]
    E = Q[:, :, :6].reshape(16, 192, -1)
    T = Q[:, :, 6:].reshape(16, 192, -1)
    person = np.arange(192) // 6
    same = person[:, None] == person[None, :]
    raw = E @ T.transpose(0, 2, 1)
    continuous, _ = channel.service(E, T, centroids[:16, :64], 20)
    return [np.mean([channel.verify_eer(row, same) for row in score])
            for score in (raw, continuous, np.round(continuous, 1))]


def absolute_thresholds(values):
    # Absolute residuals are positive errors in this helper.
    diagonal = values[:, :8].diagonal(axis1=1, axis2=2)
    best = values.min(2)
    smallest = np.unique(np.r_[-np.inf, best.ravel()])
    correct = (best[:, :8] == diagonal) & ((values[:, :8] == diagonal[..., None]).sum(2) == 1)
    objective = [((best[:, :8] <= t) & correct).sum() + (best[:, 8:] > t).sum()
                 for t in smallest]
    return diagonal.max(), smallest[np.argmax(objective)]


def tally(scores, info, status, thresholds, n):
    counts = {"Interval": readout(status)}
    missing = {"Interval": int((np.diag(status) == -1).sum())}
    for method, values in scores.items():
        if method == "Absolute":
            residual = -values
            tset, tmax = thresholds[method]
            for key, keep in (
                ("Ball", residual <= n * 0.05 + 1e-10),
                ("Absolute.set_min", residual <= tset),
                ("Absolute.max_bal", (residual <= tmax) &
                    (residual <= residual.min(1, keepdims=True) + 1e-10)),
            ):
                counts[key] = readout(np.where(keep, 1, -1))
                missing[key] = int((~np.diag(keep)).sum())
        else:
            for mode in ("set_min", "max_min", "max_bal"):
                key = method + "." + mode
                events = panel.ranking_decisions(values, info, thresholds[method], mode)
                counts[key] = measures(events)
                if mode == "set_min":
                    missing[key] = sum(j not in events[j][1] for j in range(8))
    return counts, missing


def cell(vectors, C, corpus, n):
    calibration = []
    for roll in range(12):
        X, Y = observations(vectors, C, corpus, n, 0, roll)
        _, scores, mask = infer(X, Y)
        calibration.append((scores, mask))
    flags = np.stack([m for _, m in calibration])
    thresholds = {}
    for name in calibration[0][0]:
        values = np.stack([s[name] for s, _ in calibration])
        thresholds[name] = (absolute_thresholds(-values) if name == "Absolute"
                            else panel.calibrate(values, flags))

    for group in range(1, 5):
        total = defaultdict(lambda: np.zeros(len(NAMES), dtype=np.int64))
        missing = defaultdict(int)
        for roll in range(6):
            X, Y = observations(vectors, C, corpus, n, group, roll)
            status, scores, info = infer(X, Y)
            counts, lost = tally(scores, info, status, thresholds, n)
            for key, values in counts.items():
                total[key] += values
            for key, value in lost.items():
                missing[key] += value
        yield group - 1, total, missing


def summaries(rows, missing):
    """Summarize 3 encoders x 4 banks x 4 corpora x 4 speaker groups."""
    W = panel.crossed_weights().reshape(2000, -1)
    report = {}
    for method, values in sorted(rows.items()):
        if values.shape != (3, 4, 4, 4, len(NAMES)):
            raise ValueError("Unexpected count array")
        if not (values[..., [0, 2, 4, 5, 7]].sum(-1) == 48).all():
            raise ValueError("Incomplete member block")
        if not (values[..., [1, 3, 6, 8]].sum(-1) == 48).all():
            raise ValueError("Incomplete nonmember block")
        totals = values.reshape(-1, len(NAMES)).sum(0)
        record = dict(zip(NAMES, totals.tolist()))
        if method in missing:
            record["true_excluded_or_omitted"] = int(missing[method])
        balanced = values[..., :2].sum(-1).ravel() / 96.0
        record["balanced"] = float(balanced.mean())
        record["paired_percentiles"] = np.quantile(W @ balanced, [0.025, 0.975]).tolist()
        report[method] = record
    return report


def load_arrays(folder, encoder):
    expected = {"Train": 2048, "Cohort": 1536, **dict.fromkeys(CORPORA, 480)}
    with np.load(folder / f"encoder_{encoder}.npz", allow_pickle=False) as f:
        data = {name: f[name] for name in expected}
    for name, v in data.items():
        if v.shape != (expected[name], WIDTHS[encoder]) or v.dtype != np.float32:
            raise ValueError("Unexpected embedding dimensions or dtype")
        np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1, atol=2e-6)
    return data


def run(folder):
    import torch
    import adapt

    torch.set_num_threads(1)
    totals, missing = {}, {}
    eers = defaultdict(list)
    for encoder in range(3):
        data = load_arrays(folder, encoder)
        training = torch.from_numpy(data["Train"])
        for bank in range(4):
            heads = [adapt.train(training, 128, 16, 140000 + 10000 * encoder + 100 * bank + j)[0]
                     for j in range(24)]
            for gain in (0.25, 1.0):
                C = adapt.make_pool(data, heads, gain)
                for c, name in enumerate(CORPORA):
                    Q = adapt.set_gain(heads, data[name], gain).reshape(24, 40, 12, -1)
                    eers[str(gain)].append(utility(Q, C))
                    for n in (4, 5):
                        key = f"gain_{gain}_queries_{n*n}"
                        if key not in totals:
                            totals[key] = defaultdict(
                                lambda: np.zeros((3, 4, 4, 4, len(NAMES)), dtype=np.int64)
                            )
                            missing[key] = defaultdict(int)
                        for group, counts, lost in cell(Q, C, c, n):
                            for method, row in counts.items():
                                totals[key][method][encoder, bank, c, group] = row
                            for method, value in lost.items():
                                missing[key][method] += value
            print("Completed encoder", encoder, "bank", bank, flush=True)
    return dict(
        count_per_side=9216,
        conditions={k: summaries(v, missing[k]) for k, v in totals.items()},
        eer_order=["raw", "normalized", "displayed"],
        eer_by_gain={k: np.mean(v, axis=0).tolist() for k, v in eers.items()},
    )


def main():
    if not __debug__:
        raise RuntimeError("Run Python without optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=outside)
    parser.add_argument("output", type=outside)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new aggregate output file")
    payload = run(args.embeddings)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
