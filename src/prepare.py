"""Pure input helpers. Callers supply decoded mono waveforms and source strings."""

from hashlib import sha256

import numpy as np
from scipy.signal import resample_poly


def ordering_key(identifier, libri_member=False):
    """Sort UTF-8 source strings by this digest, preserving original spelling."""
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("a nonempty source string is required")
    prefix = b"952:" if libri_member else bytes.fromhex("54 57 37 31 32 3a")
    return sha256(prefix + identifier.encode("utf-8")).digest()


def crop(samples, rate, command=False):
    """Return a centered waveform and original offset, or None if ineligible.

    Decode as float32 mono before calling. Command offsets are negative when
    padding precedes the original samples. The other inputs are at 16 kHz
    or 48 kHz and are cropped before any sample-rate conversion.
    """
    x = np.asarray(samples)
    if (
        x.ndim != 1
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or rate not in (16000, 48000)
        or (command and rate != 16000)
    ):
        raise ValueError("expected a finite mono float32 waveform at the source rate")
    if command:
        if not 12800 <= len(x) <= 16000 or x.std() < 1e-5:
            return None
        left = (16000 - len(x)) // 2
        offset = -left
        selected = np.pad(x, (left, 16000 - len(x) - left))
    else:
        if len(x) < 2 * rate:
            return None
        offset = (len(x) - 2 * rate) // 2
        selected = x[offset : offset + 2 * rate].copy()
        if rate == 48000:
            selected = np.clip(resample_poly(selected, 1, 3), -1, 1)
    if selected.std() < 1e-5:
        return None
    if np.max(np.abs(selected)) > 1.0:
        raise ValueError("decoded waveform outside the expected unit range")
    return selected, offset


def bandwidth(waves):
    """Apply the 16->8->16 kHz input path to a bank of equal-length clips."""
    x = np.asarray(waves)
    if (
        x.ndim != 2
        or not x.size
        or x.shape[1] % 2
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or np.abs(x).max() > 1.0
    ):
        raise ValueError("expected equal even lengths of finite 16 kHz float32 samples")
    down = resample_poly(x, 1, 2, axis=1)
    return np.clip(resample_poly(down, 2, 1, axis=1), -1, 1).astype(np.float32)
