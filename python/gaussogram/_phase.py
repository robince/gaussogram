"""Phase of the packed coefficients, relative to a stated reference."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._api import _band_freq_and_tiling, _resolve_top_window, scheme_bands


def coefficient_phase(
    coeffs,
    n: int,
    reference: str = "relative",
    scheme: str = "dyadic_dual_real",
    window_type: str = "gaussian",
    top_window: str | None = None,
    bands_per_octave: int = 1,
) -> NDArray[np.float64]:
    """Phase in radians, in ``[-pi, pi]``, of packed coefficients.

    Use this rather than ``np.angle(coeffs)`` to compare phase across time or
    between bands. The stored coefficients are referenced to the lower edge of
    each band, so their raw angle has no single physical meaning: for a steady
    tone at a band's centre it flips by pi at every sample.

    Parameters
    ----------
    coeffs:
        Coefficients exactly as returned by the forward transform. The last
        axis is the packed coefficient axis, so a ``(trials, output_len)``
        batch works too.
    n:
        Transform length.
    reference:
        * ``"relative"`` (default): position in the cycle at the coefficient's
          own time, 0 at a peak and ±pi at a trough. The convention of the
          analytic (Hilbert) signal and of complex wavelets.
        * ``"absolute"``: phase against a cosine at the band's centre frequency
          whose peak is at sample 0. Constant over time for a tone at the
          centre, drifting steadily for one off it. The convention of the
          S-transform.

        With ``f`` the band centre in bins and ``t`` the coefficient's time in
        samples, ``absolute = relative - 2 pi f t / n`` (mod 2 pi).
    scheme, window_type, top_window, bands_per_octave:
        Must match the forward transform.

    Notes
    -----
    The result is for analysis only. ``inverse_real`` takes the stored
    coefficients, not values rebuilt from these angles. The phase of a
    coefficient whose magnitude is near zero is noise.
    """
    if reference not in ("relative", "absolute"):
        raise ValueError(
            f"reference must be 'relative' or 'absolute', got {reference!r}"
        )
    n = int(n)
    coeffs = np.asarray(coeffs)
    if not np.iscomplexobj(coeffs):
        raise TypeError("coeffs must be complex")
    top = _resolve_top_window(top_window, None)
    lay = scheme_bands(n, scheme, window_type, top, bands_per_octave)
    total = int((lay.out_off + lay.width).max())
    if coeffs.ndim < 1 or coeffs.shape[-1] != total:
        raise ValueError(
            f"the last axis of coeffs must have length {total} for scheme "
            f"{scheme!r} with n={n}, got shape {coeffs.shape}"
        )
    freqs, _ = _band_freq_and_tiling(lay, n, scheme)

    # Sample j of a band [lo, lo + w) sits at time j*n/w and is stored as
    # relative * exp(-2 pi i lo j / w). Reduce the turns mod w in integers so
    # the rotation is exact for long records.
    turns = np.empty(total)
    for lo, w, off, f in zip(lay.src_lo, lay.width, lay.out_off, freqs):
        lo, w, off = int(lo), int(w), int(off)
        shift = lo if reference == "relative" else lo - f
        turns[off : off + w] = (shift * np.arange(w, dtype=np.int64)) % w / w
    return np.angle(coeffs * np.exp(2j * np.pi * turns))
