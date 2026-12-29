"""Build local embedding matrices from verified speech assets without downloading anything."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import io
import json
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frontend import batch_encode
from prepare import bandwidth, crop, ordering_key

CORPORA = ("Libri", "Commands", "AISHELL", "VCTK")
ENCODERS = ("voxceleb_resnet34.onnx", "voxceleb_ECAPA512.onnx", "voxceleb_CAM++.onnx")
WIDTHS = (256, 192, 512)
SHARDS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)


def outside(path):
    path = Path(path).resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("Keep assets and outputs outside the checkout")
    return path


def manifest():
    config = json.loads((ROOT / "configs/sources.json").read_text(encoding="utf8"))
    return {
        **config["sha256"],
        **{f"S{i:04d}.tar.gz": value for i, value in enumerate(config["aishell_sha256"], 2)},
    }


def check_sources(folder):
    files = manifest()
    if len(files) != 56:
        raise ValueError("Incomplete source specification")
    for name, digest in files.items():
        path = folder / name
        if not path.is_file():
            raise ValueError("Missing input file " + name)
        h = sha256()
        with path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError("Source digest mismatch for " + name)


def tar_audio(path, suffix):
    # Read members as bytes in the stream. Never extract paths to disk.
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            if entry.isfile() and entry.name.endswith(suffix):
                yield entry.name, archive.extractfile(entry).read()


def decoded(raw, rate=16000, command=False):
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if sr != rate:
        raise ValueError("Unexpected source sample rate")
    result = crop(x, rate, command)
    if result is None:
        return None
    return result[0], sha256(raw).digest()


def choose(groups, speakers, clips):
    ids = sorted((k for k, v in groups.items() if len(v) >= clips), key=ordering_key)[:speakers]
    if len(ids) != speakers:
        raise ValueError("Insufficient eligible speakers")
    return ids, [z for s in ids for _, z in sorted(groups[s], key=lambda t: t[0])[:clips]]


def libri(path, speakers, clips):
    import soundfile as sf

    groups = defaultdict(list)
    for name, raw in tar_audio(path, ".flac"):
        speaker = Path(name).parts[-3]
        if Path(name).stem.split("-")[0] != speaker:
            raise ValueError("Inconsistent speaker labels")
        key = ordering_key(name, libri_member=True)
        rows = groups[speaker]
        if len(rows) == clips and key >= rows[-1][0]:
            continue
        info = sf.info(io.BytesIO(raw))
        if info.samplerate != 16000 or info.channels != 1:
            raise ValueError("Unexpected speech format")
        if info.frames < 32000:
            continue
        item = decoded(raw)
        if item is None:
            raise ValueError("Silent eligible recording")
        rows.append((key, item))
        rows.sort(key=lambda t: t[0])
        del rows[clips:]
    return choose(groups, speakers, clips)


def records(files, columns):
    import pyarrow.parquet as pq

    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(48, columns=columns, use_threads=False):
            yield from batch.to_pylist()


def commands(path):
    groups = defaultdict(list)
    owners = {}
    for row in records([path], ["speaker_id", "file", "audio"]):
        speaker, name = row["speaker_id"], row["file"]
        if not speaker or not Path(name).name.startswith(speaker + "_nohash_"):
            continue
        item = decoded(row["audio"]["bytes"], command=True)
        if item is None:
            continue
        if owners.setdefault(item[1], speaker) != speaker:
            raise ValueError("Cross-speaker duplicate")
        groups[speaker].append((ordering_key(name), item))
    for speaker, items in groups.items():
        unique = {}
        for key, item in sorted(items, key=lambda t: t[0]):
            unique.setdefault(item[1], (key, item))
        groups[speaker] = list(unique.values())
    return choose(groups, 40, 12)[1]


def aishell(folder):
    out = []
    for j in range(2, 42):
        name = f"S{j:04d}"
        clips = {}
        files = tar_audio(folder / (name + ".tar.gz"), ".wav")
        for member, raw in sorted(files, key=lambda e: ordering_key(e[0])):
            if Path(member).parent.name != name or name + "W" not in member:
                raise ValueError("Unexpected archive layout")
            pair = decoded(raw)
            if pair is not None:
                clips.setdefault(pair[1], pair)
            if len(clips) == 12:
                break
        if len(clips) != 12:
            raise ValueError("Incomplete speaker block")
        out.extend(clips.values())
    return out


def vctk(folder):
    files = [folder / f"train-{i:05d}-of-00022.parquet" for i in SHARDS]
    mics = defaultdict(set)
    for row in records(files, ["id", "speaker_id", "duration_s", "mic_id"]):
        if row["duration_s"] >= 2.01:
            mics[row["speaker_id"], row["id"]].add(row["mic_id"])
    groups = defaultdict(list)
    for (s, uid), m in mics.items():
        if m == {"mic1", "mic2"}:
            groups[s].append(uid)
    speakers = sorted((s for s in groups if len(groups[s]) >= 14), key=ordering_key)[:40]
    if len(speakers) != 40:
        raise ValueError("Missing microphone pairs")
    keys = {(s, j) for s in speakers for j in sorted(groups[s], key=ordering_key)[:14]}
    pairs = defaultdict(dict)
    for row in records(files, ["id", "speaker_id", "audio", "path", "mic_id"]):
        s, uid, mic = row["speaker_id"], row["id"], row["mic_id"]
        if (s, uid) not in keys:
            continue
        if (not uid.startswith(s + "_") or Path(row["path"]).stem != uid + "_" + mic
                or mic in pairs[s, uid]):
            raise ValueError("Invalid microphone pairing")
        result = decoded(row["audio"]["bytes"], rate=48000)
        if result is not None:
            pairs[s, uid][mic] = result
    complete = []
    for s in speakers:
        eligible = [pairs[s, j] for j in sorted(groups[s], key=ordering_key)[:14]
                    if len(pairs[s, j]) == 2]
        if len(eligible) < 12:
            raise ValueError("Insufficient paired clips")
        complete.extend(eligible[:12])
    return [[t[mic] for t in complete] for mic in ("mic1", "mic2")]


def assemble(folder):
    fit, train = libri(folder / "train-clean-100.tar.gz", 224, 16)
    test, query = libri(folder / "test-clean.tar.gz", 40, 12)
    if set(fit).intersection(test):
        raise ValueError("Training and test speakers overlap")
    main, alternate = vctk(folder)
    groups = {
        "Train": train[:2048], "Cohort": train[2048:], "Libri": query,
        "Commands": commands(folder / "test-00000-of-00001.parquet"),
        "AISHELL": aishell(folder), "VCTK": main, "Mic2": alternate,
    }
    sources, pcm = set(), set()
    for clips in groups.values():
        for clip, digest in clips:
            sources.add(digest)
            pcm.add(sha256(clip.tobytes()).digest())
    if len(sources) != 5984 or len(pcm) != 5984:
        raise ValueError("Duplicate or incomplete recordings")
    waves = {key: np.stack([x for x, _ in items]) for key, items in groups.items()}
    for key in CORPORA:
        waves[key + "_8k"] = bandwidth(waves[key])
    return waves


def encode(local_model, x):
    return np.concatenate([
        batch_encode(local_model, x[i:i + 128], threads=3, batch_size=16)
        for i in range(0, len(x), 128)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=outside)
    parser.add_argument("output", type=outside)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    check_sources(args.assets)
    print("Verified all source digests")
    if args.verify_only:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    waves = assemble(args.assets)
    for j, (name, dim) in enumerate(zip(ENCODERS, WIDTHS)):
        data = {k: encode(args.assets / name, w) for k, w in waves.items()}
        if sum(map(len, data.values())) != 7904 or any(x.shape[1] != dim for x in data.values()):
            raise ValueError("Invalid encoder output")
        with (args.output / f"encoder_{j}.npz").open("xb") as stream:
            np.savez(stream, **data)
        print("Completed encoder", j)


if __name__ == "__main__":
    main()
