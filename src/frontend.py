"""16 kHz WeSpeaker features and unit-length CPU ONNX embeddings.

See PROTOCOL.md for the upstream recipe, pinned packages and smoke checks.
Input arrays always contain mono, normalized float32 samples at 16 kHz.
"""

from functools import lru_cache
import os
from pathlib import Path

import numpy as np


def _check_wave(wav, name):
    x = np.asarray(wav)
    if x.ndim != 1 or x.size < 400:
        raise ValueError(f"{name}: expected mono [samples >= 400], got {x.shape}")
    if x.dtype != np.float32:
        raise TypeError(f"{name}: expected normalized float32, got {x.dtype}")
    if not np.isfinite(x).all() or x.min() < -1 or x.max() > 1:
        raise ValueError(f"{name}: samples must be finite and in [-1, 1]")
    return x


def _extract(x):
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    frame = opts.frame_opts
    frame.samp_freq = 16000.0
    frame.frame_length_ms = 25.0
    frame.frame_shift_ms = 10.0
    frame.window_type = "hamming"
    frame.dither = 0.0
    frame.snip_edges = True
    frame.preemph_coeff = 0.97
    frame.remove_dc_offset = True
    frame.round_to_power_of_two = True
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = 0.0
    opts.use_energy = False
    opts.use_log_fbank = True
    opts.use_power = True

    # A fresh extractor per utterance prevents history leaking across clips.
    extractor = knf.OnlineFbank(opts)
    extractor.accept_waveform(16000, (x * np.float32(32768)).tolist())
    extractor.input_finished()
    frames = 1 + (x.size - 400) // 160
    if extractor.num_frames_ready != frames:
        raise RuntimeError(f"Expected {frames} frames, got {extractor.num_frames_ready}")
    feats = np.array([extractor.get_frame(t) for t in range(frames)], dtype=np.float32)
    if feats.shape != (frames, 80) or not np.isfinite(feats).all():
        raise ValueError(f"Invalid filterbank features of shape {feats.shape}")
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


def fbank(wav):
    """Return [time, 80] float32 log-mel features with utterance-level CMN."""
    return _extract(_check_wave(wav, "wav"))


@lru_cache(maxsize=3)
def _open_session(path, threads, identity):
    # identity keys the cache by process and file metadata, not path alone.
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    sess.disable_fallback()
    if sess.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX providers: {sess.get_providers()}")
    return sess


def _session(model_path, threads):
    path = Path(model_path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("model_path must point to a file")
    stat = path.stat()
    key = (os.getpid(), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _open_session(str(path), threads, key)


def _fixed(dim):
    return isinstance(dim, (int, np.integer))


def _layout(session, n, frames, batch_size):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected one input and one output in the WeSpeaker graph")
    src, dst = inputs[0], outputs[0]
    if (src.name, dst.name) != ("feats", "embs") or any(
        arg.type != "tensor(float)" for arg in (src, dst)
    ):
        raise ValueError(f"Expected float32 feats -> embs, got {src} -> {dst}")
    if len(src.shape) != 3 or len(dst.shape) != 2:
        raise ValueError(f"Expected [B,T,80] -> [B,D], got {src.shape} -> {dst.shape}")
    for dim, expected in zip(src.shape[1:], (frames, 80)):
        if _fixed(dim) and dim != expected:
            raise ValueError(f"Input graph {src.shape} cannot accept [B,{frames},80]")
    static = {v for v in (src.shape[0], dst.shape[0]) if _fixed(v)}
    if len(static) > 1:
        raise ValueError("Conflicting static input and output batch sizes")
    if static:
        fixed = static.pop()
        if fixed < 1 or fixed > batch_size or n % fixed:
            raise ValueError(f"Cannot encode {n} rows with fixed B={fixed} and limit {batch_size}")
        batch_size = fixed
    return batch_size, dst.shape[1] if _fixed(dst.shape[1]) else None


def _unit_rows(raw, n, width, start):
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float32:
        raise TypeError(f"Batch at row {start}: expected a float32 embedding array")
    if (
        raw.ndim != 2
        or raw.shape[0] != n
        or raw.shape[1] < 1
        or (width is not None and raw.shape[1] != width)
    ):
        raise ValueError(f"Batch at row {start}: invalid embedding shape {raw.shape}")
    norms = np.linalg.norm(raw.astype(np.float64), axis=1, keepdims=True)
    bad = np.flatnonzero(~np.isfinite(norms) | (norms <= 0))
    if bad.size:
        raise ValueError(f"Nonfinite or zero embedding at row {start + int(bad[0])}")
    result = (raw / norms).astype(np.float32)
    if not np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=2e-6, rtol=0):
        raise ArithmeticError(f"Batch at row {start}: failed unit-norm check")
    return result


def batch_encode(model_path, waves, threads=3, batch_size=16):
    """Encode equal-length 16 kHz clips [N,S] as float32 unit rows [N,D]."""
    for name, value in (("threads", threads), ("batch_size", batch_size)):
        if isinstance(value, bool) or not _fixed(value) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    xs = [_check_wave(x, f"waves[{i}]") for i, x in enumerate(waves)]
    if not xs or any(x.size != xs[0].size for x in xs):
        raise ValueError("waves must contain at least one clip and all lengths must match")
    n = len(xs)
    frames = 1 + (xs[0].size - 400) // 160
    sess = _session(model_path, int(threads))
    step, width = _layout(sess, n, frames, int(batch_size))
    chunks = []
    for start in range(0, n, step):
        feats = np.stack([_extract(x) for x in xs[start : start + step]])
        (raw,) = sess.run(["embs"], {"feats": feats})
        unit = _unit_rows(raw, len(feats), width, start)
        width = unit.shape[1]
        chunks.append(unit)
    return np.concatenate(chunks, axis=0)


if __name__ == "__main__":
    # Synthetic input only. No weight file, corpus, session or model call.
    from importlib.metadata import version
    import onnxruntime as ort

    print({k: version(k) for k in ("numpy", "kaldi-native-fbank", "onnxruntime")})
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CPUExecutionProvider unavailable")
    rng = np.random.default_rng(31)
    signal = rng.uniform(-0.5, 0.5, 32000).astype(np.float32)
    for length, count in ((400, 1), (559, 1), (560, 2), (16000, 98), (32000, 198)):
        f = fbank(signal[:length])
        np.testing.assert_equal((f.shape, f.dtype), ((count, 80), np.dtype("float32")))
        np.testing.assert_allclose(f.mean(0), 0, rtol=0, atol=4e-5)
        np.testing.assert_array_equal(f, fbank(signal[:length]))
    np.testing.assert_array_equal(fbank(np.zeros(400, np.float32)), np.zeros((1, 80)))
    print("Synthetic filterbank and provider checks passed. No model was run.")
