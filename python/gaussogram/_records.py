"""Helpers for real recordings: arbitrary lengths, record edges and calibrated
power. All work on top of the transform, which stays circular and of
power-of-two length."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ._api import BandLayout, _resolve_top_window, gft1d, gft1d_real, scheme_bands


class PaddedSignal(NamedTuple):
    """A signal prepared by :func:`pad_signal`."""

    x: NDArray[np.float64]      #: padded signal(s); last axis has length ``n``
    start: int                  #: index of the first original sample
    length: int                 #: number of original samples
    trend: NDArray[np.float64]  #: what ``detrend`` removed, original length

    @property
    def n(self) -> int:
        """Transform length."""
        return self.x.shape[-1]

    def restore(self, y) -> NDArray[np.float64]:
        """Cut the original samples out of a length-``n`` signal (for example
        the output of ``inverse_real``) and add the trend back."""
        y = np.asarray(y)
        if y.shape[-1] != self.n:
            raise ValueError(f"last axis must have length {self.n}, got {y.shape}")
        return y[..., self.start : self.start + self.length] + self.trend


def pad_signal(
    x, min_pad: int = 0, mode: str = "reflect", detrend: str | None = None
) -> PaddedSignal:
    """Pad real signals of any length to a power of two for the transform.

    The transform needs a power-of-two length and treats the signal as
    circular, so activity at one end of the record leaks into the other and a
    jump between the two ends looks like a broadband event. Padding separates
    the ends. Use :func:`coefficient_valid` afterwards to find the coefficients
    that the padding does not affect.

    Parameters
    ----------
    x:
        Real array; the last axis is time. Must be finite.
    min_pad:
        Least number of samples to add at **each** end. The length is then
        rounded up to a power of two (at least 8). With the default 0, a signal
        whose length is already a power of two is not padded at all.
    mode:
        ``"reflect"`` (default) mirrors the signal about its end samples, which
        avoids a jump. ``"zero"`` pads with zeros.
    detrend:
        ``None`` (default), ``"constant"`` to remove the mean, or ``"linear"``
        to remove the least-squares line, before padding. A slow drift makes
        the two ends of the record differ, so remove it if it is not of
        interest.
    """
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise TypeError("x must be real")
    x = x.astype(np.float64)
    if x.ndim < 1 or x.shape[-1] < 2:
        raise ValueError(f"x needs at least 2 samples on its last axis, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or infinite values")
    if int(min_pad) != min_pad or min_pad < 0:
        raise ValueError(f"min_pad must be a non-negative integer, got {min_pad!r}")
    if mode not in ("reflect", "zero"):
        raise ValueError(f"mode must be 'reflect' or 'zero', got {mode!r}")

    length = x.shape[-1]
    if detrend is None:
        trend = np.zeros_like(x)
    elif detrend in ("constant", "linear"):
        trend = np.broadcast_to(x.mean(axis=-1, keepdims=True), x.shape).copy()
        if detrend == "linear":
            t = np.arange(length) - (length - 1) / 2.0
            slope = (x @ t) / (t @ t)
            trend += np.multiply.outer(slope, t)
    else:
        raise ValueError(
            f"detrend must be None, 'constant' or 'linear', got {detrend!r}"
        )

    n = max(8, 1 << (length + 2 * int(min_pad) - 1).bit_length())
    start = (n - length) // 2
    pad = [(0, 0)] * (x.ndim - 1) + [(start, n - length - start)]
    padded = np.pad(x - trend, pad, mode="reflect" if mode == "reflect" else "constant")
    return PaddedSignal(np.ascontiguousarray(padded), start, length, trend)


def _band_screens(
    n: int, scheme: str, window_type: str, top_window, bands_per_octave: int
) -> tuple[BandLayout, list[NDArray[np.float64]]]:
    """Band layout and each band's frequency window, read off the transform of
    an impulse so that it follows every option exactly."""
    top = _resolve_top_window(top_window, None)
    lay = scheme_bands(n, scheme, window_type, top, bands_per_octave)
    if scheme == "dyadic_complex":
        delta = np.zeros(n, dtype=np.complex128)
        delta[0] = 1.0
        c = gft1d(delta, window_type)
    else:
        delta = np.zeros(n)
        delta[0] = 1.0
        c = gft1d_real(delta, scheme, window_type, top, bands_per_octave)
    return lay, [
        np.fft.fft(c[o : o + w]).real for w, o in zip(lay.width, lay.out_off)
    ]


def _response_reach(screen: NDArray[np.float64], n: int, tol: float) -> float:
    """Smallest ``T`` (samples) such that at most ``tol`` of the energy of the
    band's time response lies further than ``T`` from its centre."""
    w = len(screen)
    if w == 1:
        return np.inf  # constant over the whole record
    m = 8 * w  # interpolate the response between the band's own samples
    energy = np.abs(np.fft.ifft(screen, m)) ** 2
    # Fold +t and -t together: energy at distance k * n / m, k = 0..m/2.
    folded = energy[: m // 2 + 1].copy()
    folded[1 : m // 2] += energy[: m // 2 : -1]
    outside = 1.0 - np.cumsum(folded) / folded.sum()
    return int(np.argmax(outside <= tol)) * n / m


def coefficient_valid(
    n: int,
    start: int = 0,
    length: int | None = None,
    tol: float = 0.01,
    scheme: str = "dyadic_dual_real",
    window_type: str = "gaussian",
    top_window: str | None = None,
    bands_per_octave: int = 1,
) -> NDArray[np.bool_]:
    """Mask of the coefficients that do not depend on the record's edges (the
    counterpart of a wavelet transform's cone of influence).

    A coefficient is valid if at least ``1 - tol`` of the energy of its time
    response lies inside the recorded samples ``[start, start + length)``.
    The response is computed from the actual window of each band, so windows
    that ring (``"box"``, or the Gaussian at high ``bands_per_octave``) lose
    more coefficients. Width-1 bands, including DC and Nyquist, span the whole
    record and are never valid.

    ``start`` and ``length`` are those of :class:`PaddedSignal`; the defaults
    describe an unpadded record of length ``n``. The other options must match
    the forward transform.
    """
    n = int(n)
    length = n - start if length is None else length
    if not (0 <= start and 1 <= length and start + length <= n):
        raise ValueError(f"[{start}, {start + length}) is not inside [0, {n})")
    if not 0.0 < tol < 1.0:
        raise ValueError(f"tol must be between 0 and 1, got {tol!r}")
    lay, screens = _band_screens(n, scheme, window_type, top_window, bands_per_octave)
    valid = np.zeros(int((lay.out_off + lay.width).max()), dtype=bool)
    for w, off, screen in zip(lay.width, lay.out_off, screens):
        w, off = int(w), int(off)
        reach = _response_reach(screen, n, tol)
        t = np.arange(w) * (n / w)
        valid[off : off + w] = (t - reach >= start) & (t + reach <= start + length - 1)
    return valid


def coefficient_power(
    coeffs,
    n: int,
    fs: float = 1.0,
    scaling: str = "density",
    scheme: str = "dyadic_dual_real",
    window_type: str = "gaussian",
    top_window: str | None = None,
    bands_per_octave: int = 1,
) -> NDArray[np.float64]:
    """Calibrated one-sided power of packed coefficients (real schemes).

    Raw ``|coeffs|**2`` depends on each band's width and window. This removes
    that dependence, with the same two conventions as ``scipy.signal``:

    * ``scaling="density"`` (default): power spectral density in
      ``signal**2 / Hz``. White noise of variance ``s**2`` averages
      ``2 * s**2 / fs`` in every band (half that at DC and Nyquist).
    * ``scaling="spectrum"``: power in ``signal**2``. A sinusoid of amplitude
      ``A`` at a band's centre gives ``A**2 / 2``. Off-centre tones read lower,
      by the band's window gain.

    The last axis of ``coeffs`` is the packed coefficient axis. ``n`` is the
    transform length (after any padding), ``fs`` the sampling rate in Hz, and
    the other options must match the forward transform. The two tilings of
    ``dyadic_dual_real`` overlap, so do not sum over both to get total power.
    """
    if scheme == "dyadic_complex":
        raise ValueError("coefficient_power supports the real schemes only")
    if scaling not in ("density", "spectrum"):
        raise ValueError(f"scaling must be 'density' or 'spectrum', got {scaling!r}")
    if not (np.isfinite(fs) and fs > 0):
        raise ValueError(f"fs must be positive, got {fs!r}")
    n = int(n)
    coeffs = np.asarray(coeffs)
    lay, screens = _band_screens(n, scheme, window_type, top_window, bands_per_octave)
    total = int((lay.out_off + lay.width).max())
    if coeffs.ndim < 1 or coeffs.shape[-1] != total:
        raise ValueError(
            f"the last axis of coeffs must have length {total} for scheme "
            f"{scheme!r} with n={n}, got shape {coeffs.shape}"
        )
    factor = np.empty(total)
    for lo, w, off, screen in zip(lay.src_lo, lay.width, lay.out_off, screens):
        lo, w, off = int(lo), int(w), int(off)
        sides = 1.0 if lo in (0, n // 2) else 2.0
        if scaling == "density":
            f = sides * w**2 / (n * fs * np.sum(screen**2))
        else:
            f = sides * (w / n) ** 2
        factor[off : off + w] = f
    return np.abs(coeffs) ** 2 * factor
