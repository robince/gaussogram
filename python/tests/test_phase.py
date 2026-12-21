import numpy as np
import pytest

import gaussogram as g


def wrap(a):
    return np.angle(np.exp(1j * a))


def direct(x, scheme, bpo, reference):
    """Phase from the definition: band-pass the spectrum with the band's own
    window, evaluate the analytic signal at each coefficient's time, and, for
    the absolute reference, demodulate by the centre frequency."""
    n = len(x)
    X = np.fft.fft(x)
    lay = g.scheme_bands(n, scheme, bands_per_octave=bpo)
    delta = np.zeros(n, dtype=x.dtype)
    delta[0] = 1.0
    if scheme == "dyadic_complex":
        impulse = g.gft1d(delta)
    else:
        impulse = g.gft1d_real(delta, scheme=scheme, bands_per_octave=bpo)
    geo = g.coefficient_geometry(n, scheme, bands_per_octave=bpo)
    out = np.empty(len(impulse), complex)
    for lo, w, off in zip(lay.src_lo, lay.width, lay.out_off):
        k = np.arange(lo, lo + w)
        screen = np.fft.fft(impulse[off : off + w])
        t = np.arange(w) * (n // w)
        out[off : off + w] = np.exp(2j * np.pi * np.outer(t, k) / n) @ (X[k] * screen) / w
    if reference == "absolute":
        out = out * np.exp(-2j * np.pi * geo.freq * geo.time / n)
    return np.angle(out)


@pytest.mark.parametrize("reference", ["relative", "absolute"])
@pytest.mark.parametrize(
    "scheme, bpo",
    [("dyadic_real", 1), ("dyadic_real", 4), ("dyadic_dual_real", 1),
     ("dyadic_dual_real", 2), ("dyadic_dual_real", 4), ("dyadic_complex", 1)],
)
def test_phase_matches_direct_transform(scheme, bpo, reference):
    n = 256
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    if scheme == "dyadic_complex":
        x = x + 1j * rng.standard_normal(n)
        c = g.gft1d(x)
    else:
        c = g.gft1d_real(x, scheme=scheme, bands_per_octave=bpo)
    got = g.coefficient_phase(c, n, reference, scheme, bands_per_octave=bpo)
    assert np.max(np.abs(wrap(got - direct(x, scheme, bpo, reference)))) < 1e-9


def test_steady_tone_in_both_tilings():
    n, phi = 1024, 0.7
    geo = g.coefficient_geometry(n)
    for fc, tiling in ((96, 0), (64, 1)):
        x = np.cos(2 * np.pi * fc * np.arange(n) / n + phi)
        c = g.gft1d_real(x)
        s = (geo.freq == fc) & (geo.tiling == tiling)
        absolute = g.coefficient_phase(c, n, "absolute")[s]
        relative = g.coefficient_phase(c, n)[s]
        np.testing.assert_allclose(absolute, phi, atol=1e-9)
        np.testing.assert_allclose(
            wrap(relative - (2 * np.pi * fc * geo.time[s] / n + phi)), 0, atol=1e-9)
        # The raw angle flips by pi at every sample.
        assert np.all(np.abs(wrap(np.diff(np.angle(c[s])))) > 3.1)


def test_batch_and_validation():
    n = 128
    h = g.Gaussogram1d(n)
    C = h.forward_batch(np.random.default_rng(1).standard_normal((3, n)))
    P = g.coefficient_phase(C, n)
    assert P.shape == C.shape
    np.testing.assert_array_equal(P[1], g.coefficient_phase(C[1], n))
    with pytest.raises(ValueError, match="reference"):
        g.coefficient_phase(C, n, "raw")
    with pytest.raises(ValueError, match="last axis"):
        g.coefficient_phase(C[:, :-1], n)
    with pytest.raises(TypeError, match="complex"):
        g.coefficient_phase(np.abs(C), n)
