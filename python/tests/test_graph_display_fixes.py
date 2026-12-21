import numpy as np
import pytest

import gaussogram as g


@pytest.mark.parametrize("scheme", ["dyadic_real", "dyadic_dual_real"])
@pytest.mark.parametrize("bpo", [1, 4])
@pytest.mark.parametrize("circular", [False, True])
def test_nyquist_coefficient_has_no_edges(scheme, bpo, circular):
    n = 256
    geo = g.coefficient_geometry(n, scheme, bands_per_octave=bpo)
    adj = g.coefficient_adjacency(n, scheme, bands_per_octave=bpo, circular=circular)
    nyquist = np.flatnonzero(geo.freq == n // 2)
    assert len(nyquist) == 1
    assert not np.any(adj.edge_index == nyquist[0])
    # No other coefficient is a hub, and every other one is connected.
    degree = np.bincount(adj.edge_index.ravel(), minlength=len(geo.freq))
    assert degree.max() < 20
    assert np.all(np.delete(degree, nyquist) > 0)


def test_complex_scheme_keeps_all_band_edges():
    # Its bins from N/2 up are ordinary negative frequencies, not a Nyquist band.
    n = 64
    adj = g.coefficient_adjacency(n, "dyadic_complex")
    assert np.all(np.bincount(adj.edge_index.ravel(), minlength=n) > 0)


@pytest.mark.parametrize("n", [8, 16, 64, 256])
def test_complex_band_centre_is_the_window_peak(n):
    geo = g.coefficient_geometry(n, "dyadic_complex")
    delta = np.zeros(n, complex)
    delta[0] = 1.0
    c = g.gft1d(delta)
    lay = g.scheme_bands(n, "dyadic_complex")
    for lo, w, off in zip(lay.src_lo, lay.width, lay.out_off):
        peak = lo + int(np.argmax(np.abs(np.fft.fft(c[off : off + w]))))
        assert geo.freq[off] == (peak - n if lo >= n // 2 else peak)


def test_box_gauss_grid_uses_flat_weights():
    # dyadic_real is disjoint, so flat weights reproduce the block rendering;
    # in the dual scheme overlapping bands are averaged with equal weight.
    n = 128
    x = np.random.default_rng(0).standard_normal(n)
    c = g.gft1d_real(x, window_type="box")
    got = g.to_grid(c, n, window_type="box", interp_freq="gauss", interp="nearest")
    lay = g.scheme_bands(n, window_type="box")
    f = 40
    rows = []
    for lo, w, off in zip(lay.src_lo, lay.width, lay.out_off):
        if lo <= f < lo + w:
            rows.append(np.abs(c[off : off + w])[0])
    assert len(rows) == 2
    np.testing.assert_allclose(got[f, 0], np.mean(rows), rtol=1e-12)
