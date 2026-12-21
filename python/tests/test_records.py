import numpy as np
import pytest

import gaussogram as g

OPTS = [
    dict(scheme="dyadic_real"),
    dict(scheme="dyadic_dual_real"),
    dict(scheme="dyadic_dual_real", bands_per_octave=4),
    dict(scheme="dyadic_dual_real", window_type="box", bands_per_octave=2),
]


# ---- padding -----------------------------------------------------------------


@pytest.mark.parametrize("length", [2, 5, 100, 256, 1000])
@pytest.mark.parametrize("mode", ["reflect", "zero"])
@pytest.mark.parametrize("detrend", [None, "constant", "linear"])
def test_pad_round_trip(length, mode, detrend):
    x = np.random.default_rng(0).standard_normal(length) + 3 + 0.1 * np.arange(length)
    p = g.pad_signal(x, min_pad=7, mode=mode, detrend=detrend)
    assert p.n >= 8 and p.n & (p.n - 1) == 0
    assert p.start >= 7 and p.n - p.start - p.length >= 7
    np.testing.assert_allclose(p.restore(p.x), x, atol=1e-12)
    np.testing.assert_allclose(p.restore(g.inverse_real(g.gft1d_real(p.x))), x, atol=1e-10)


def test_pad_details():
    x = np.arange(5.0)
    np.testing.assert_array_equal(g.pad_signal(x).x, [1, 0, 1, 2, 3, 4, 3, 2])
    np.testing.assert_array_equal(g.pad_signal(x, mode="zero").x, [0, 0, 1, 2, 3, 4, 0, 0])
    assert np.allclose(g.pad_signal(2 + 3 * x, detrend="linear").x, 0)
    # A power-of-two length is left alone unless padding is asked for.
    assert g.pad_signal(np.ones(64)).n == 64
    assert g.pad_signal(np.ones(64), min_pad=1).n == 128
    # Integers and batches; each row gets its own trend.
    X = np.stack([np.arange(100), 5 - 2 * np.arange(100)])
    p = g.pad_signal(X, detrend="linear")
    assert p.x.shape == (2, 128) and np.allclose(p.x, 0)
    np.testing.assert_allclose(p.restore(p.x), X, atol=1e-10)
    g.Gaussogram1d(p.n).forward_batch(p.x)


@pytest.mark.parametrize(
    "bad", [dict(x=[1.0]), dict(x=[1.0, np.nan]), dict(x=np.ones(4), min_pad=-1),
            dict(x=np.ones(4), mode="wrap"), dict(x=np.ones(4), detrend="mean")])
def test_pad_rejects(bad):
    with pytest.raises(ValueError):
        g.pad_signal(**bad)
    with pytest.raises(TypeError):
        g.pad_signal(np.ones(4, complex))


# ---- edge mask ---------------------------------------------------------------


@pytest.mark.parametrize("start, length", [(200, 600), (128, 769)])
@pytest.mark.parametrize("opts", OPTS + [dict(window_type="box")])
def test_valid_coefficients_ignore_what_is_outside(opts, start, length):
    n = 1024
    valid = g.coefficient_valid(n, start, length, **opts)
    assert 0.2 < valid.mean() < length / n
    # Energy a coefficient takes from outside the record, for white noise.
    outside = np.ones(n, bool)
    outside[start : start + length] = False
    h = g.Gaussogram1d(n, **opts)
    total, out = np.zeros(len(valid)), np.zeros(len(valid))
    for s in range(n):
        x = np.zeros(n)
        x[s] = 1.0
        e = np.abs(h.forward(x)) ** 2
        total += e
        out += e * outside[s]
    frac = out / total
    assert frac[valid].max() <= 0.01 + 1e-12  # the default tol, exactly
    if opts.get("window_type") == "box":
        return  # its side lobes reach about 10 samples, so little is left
    # Not needlessly strict: what is rejected inside the record is near an edge.
    geo = g.coefficient_geometry(n, **opts)
    wide = geo.df >= 32
    mid = np.abs(geo.time - (start + length / 2)) < length / 8
    assert np.all(valid[wide & mid])


def test_valid_unpadded_and_errors():
    n = 512
    valid = g.coefficient_valid(n)
    geo = g.coefficient_geometry(n)
    assert not valid[geo.time == 0].any()
    assert not valid[geo.df == 1].any()
    assert g.coefficient_valid(n, tol=0.1).sum() > valid.sum()
    for bad in (dict(start=-1), dict(start=10, length=n), dict(tol=0.0)):
        with pytest.raises(ValueError):
            g.coefficient_valid(n, **bad)


# ---- calibrated power --------------------------------------------------------


@pytest.mark.parametrize("opts", OPTS)
def test_density_is_flat_for_white_noise(opts):
    n, fs, sd, trials = 256, 200.0, 1.7, 4000
    X = sd * np.random.default_rng(0).standard_normal((trials, n))
    P = g.coefficient_power(g.Gaussogram1d(n, **opts).forward_batch(X), n, fs=fs, **opts)
    geo = g.coefficient_geometry(n, **opts)
    want = np.where((geo.freq == 0) | (geo.freq == n // 2), 1.0, 2.0) * sd**2 / fs
    np.testing.assert_allclose(P.mean(axis=0) / want, 1.0, atol=0.12)


@pytest.mark.parametrize("opts", OPTS)
def test_spectrum_reads_tone_power(opts):
    n, amp = 512, 3.0
    geo = g.coefficient_geometry(n, **opts)
    for fc in np.unique(geo.freq[geo.df >= 8]):
        c = g.gft1d_real(amp * np.cos(2 * np.pi * fc * np.arange(n) / n + 0.3), **opts)
        P = g.coefficient_power(c, n, scaling="spectrum", **opts)
        s = (geo.freq == fc) & (geo.df == geo.df[geo.freq == fc].max())
        np.testing.assert_allclose(P[s], amp**2 / 2, rtol=1e-9)
    P = g.coefficient_power(g.gft1d_real(np.full(n, amp), **opts), n,
                            scaling="spectrum", **opts)
    np.testing.assert_allclose(P[0], amp**2)


def test_power_rejects():
    c = g.gft1d_real(np.ones(64))
    for bad in (dict(scaling="psd"), dict(fs=0.0), dict(scheme="dyadic_complex")):
        with pytest.raises(ValueError):
            g.coefficient_power(c, 64, **bad)
    with pytest.raises(ValueError, match="last axis"):
        g.coefficient_power(c[:-1], 64)


# ---- physical units ----------------------------------------------------------


def test_geometry_units():
    n, fs = 256, 500.0
    bins, phys = g.coefficient_geometry(n), g.coefficient_geometry(n, fs=fs, start=20)
    np.testing.assert_allclose(phys.time, (bins.time - 20) / fs)
    np.testing.assert_allclose(phys.freq, bins.freq * fs / n)
    np.testing.assert_allclose(phys.dt * phys.df, 1.0)
    np.testing.assert_allclose(phys.logf, bins.logf + np.log2(fs / n))
    np.testing.assert_array_equal(phys.level, bins.level)
    with pytest.raises(ValueError, match="fs"):
        g.coefficient_geometry(n, fs=-1.0)
