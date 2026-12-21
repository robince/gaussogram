import numpy as np
import pytest

import gaussogram as g


def leakage(n, bpo, window_type):
    """Worst band's fraction of impulse energy more than two samples from the
    impulse, averaged over impulse positions. Interior octave [n/8, n/4)."""
    lay = g.scheme_bands(n, window_type=window_type, bands_per_octave=bpo)
    h = g.Gaussogram1d(n, window_type=window_type, bands_per_octave=bpo)
    worst = 0.0
    for lo, w, off in zip(lay.src_lo, lay.width, lay.out_off):
        if lo < n // 8 or lo + w > n // 4:
            continue
        dt = n // w
        frac = []
        for s in range(n // 2, n // 2 + dt):
            x = np.zeros(n)
            x[s] = 1.0
            e = np.abs(h.forward(x)[off : off + w]) ** 2
            frac.append(e[np.abs(np.arange(w) * dt - s) > 2 * dt].sum() / e.sum())
        worst = max(worst, np.mean(frac))
    return worst


@pytest.mark.parametrize("bpo", [1, 2, 4, 8])
def test_matched_window_does_not_ring(bpo):
    assert leakage(1024, bpo, "matched") < 0.003
    if bpo > 1:
        assert leakage(1024, bpo, "gaussian") > 0.01


@pytest.mark.parametrize("scheme", ["dyadic_real", "dyadic_dual_real"])
@pytest.mark.parametrize("bpo", [1, 2, 4, 8])
@pytest.mark.parametrize("n", [16, 256, 4096])
def test_round_trip(scheme, bpo, n):
    x = np.random.default_rng(0).standard_normal(n)
    c = g.gft1d_real(x, scheme=scheme, window_type="matched", bands_per_octave=bpo)
    xr = g.inverse_real(c, window_type="matched", bands_per_octave=bpo)
    np.testing.assert_allclose(xr, x, atol=1e-11)


@pytest.mark.parametrize("bpo", [1, 2, 4, 8])
def test_dual_frame_is_well_conditioned(bpo):
    n = 1024
    lay = g.scheme_bands(n, window_type="matched", bands_per_octave=bpo)
    delta = np.zeros(n)
    delta[0] = 1.0
    c = g.gft1d_real(delta, window_type="matched", bands_per_octave=bpo)
    power = np.zeros(n // 2 + 1)
    for lo, w, off in zip(lay.src_lo, lay.width, lay.out_off):
        power[lo : lo + w] += np.abs(np.fft.fft(c[off : off + w])) ** 2
    assert power.min() > 0.39
    assert power.max() / power.min() < 5.5


@pytest.mark.parametrize("top_window", ["wide", "gaussian", "flat"])
def test_gauss_grid_uses_the_matched_window(top_window):
    # Column 0 of the grid must equal the window-weighted mean of the bands.
    n, bpo = 256, 2
    opts = dict(window_type="matched", top_window=top_window, bands_per_octave=bpo)
    delta = np.zeros(n)
    delta[0] = 1.0
    cd = g.gft1d_real(delta, **opts)
    c = g.gft1d_real(np.random.default_rng(1).standard_normal(n), **opts)
    lay = g.scheme_bands(n, **opts)
    num, den = np.zeros(n // 2 + 1), np.zeros(n // 2 + 1)
    for lo, w, off in zip(lay.src_lo, lay.width, lay.out_off):
        screen = np.fft.fft(cd[off : off + w]).real
        num[lo : lo + w] += screen * np.abs(c[off])
        den[lo : lo + w] += screen
    grid = g.to_grid(c, n, interp_freq="gauss", **opts)
    np.testing.assert_allclose(grid[:, 0], num / den, atol=1e-9)
