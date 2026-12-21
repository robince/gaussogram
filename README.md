# gaussogram

A parsimonious, adaptive time–frequency representation — a fast **Gaussian
S-transform** (a member of the *General Fourier Family Transform*, GFT), with a
small Rust core and Python / MATLAB interfaces.

Like a short-time Fourier transform, it produces local frequency spectra; like a
wavelet transform, it gives **progressive (constant-Q) resolution** — trading
frequency resolution for time resolution as frequency rises, so high-frequency
events are localized more sharply in time. Crucially it is **parsimonious**: a
length-`N` signal is represented by `~N` coefficients in `O(N log N)`, instead of
the dense `N × N/2` grid of a full S-transform.

## Background & attribution

This is a from-scratch reimplementation of the fast, frequency-domain GFT
algorithm, taking the reference C/Python library
[**fst-uofc**](https://github.com/robince/fst-uofc) as its specification.

The algorithm is published in:

> R. A. Brown, M. L. Lauzon, and R. Frayne, *"A General Description of Linear
> Time-Frequency Transforms and Formulation of a Fast, Invertible Transform That
> Samples the Continuous S-Transform Spectrum Nonredundantly,"* IEEE
> Transactions on Signal Processing, **58**, 281–290, 2010.

If you publish work using the GFT, please cite that paper. The original library
is © UTI Limited Partnership (authors R. A. Brown, M. L. Lauzon, R. Frayne); see
the fst-uofc repository for its license terms.

## Transforms / schemes

The partition of the frequency axis is chosen by a `scheme`. The default fixes
the Gaussian "dead zones" at octave joins that the single dyadic cover suffers.

| scheme | input | output length | invertible | notes |
|---|---|---|---|---|
| `dyadic_dual_real` *(default)* | real | `N − 1` | yes (least-squares frame inverse) | dyadic cover **plus** half-octave-offset bands centred on the octave joins, to rescue tones that fall into the single cover's dead zones; the top band's window is widened (`top_window="wide"`) to cover the bins below Nyquist, which no offset band reaches |
| `dyadic_real` | real | `N/2 + 1` | **yes** | baseline single dyadic cover; the invertible, critically-sampled transform |
| `dyadic_complex` | complex | `N` | no | symmetric complex dyadic scheme (port of the legacy complex transform); min `N = 8` |

`N` must be a power of two; `pad_signal` prepares records of any other length (see
*Real recordings*). The `window_type` option sets the frequency taper of
each band:

- `"gaussian"` *(default)*: the S-transform Gaussian, whose width is set by the
  band's centre frequency (`σ = fc/2π` bins).
- `"matched"`: a Gaussian whose width is set by the band's own width
  (`σ = width/4` bins). Recommended with `bands_per_octave >= 2` (see below).
- `"box"`: no taper.

If you edit coefficients before inverting (thresholding, masking, denoising),
prefer `dyadic_dual_real`. The `dyadic_real` inverse has to divide by its window,
which falls to a gain of about 0.11 at the band edges at `bands_per_octave = 1`,
so changes there are strongly amplified: at `N = 1024` its condition number (ratio
of the largest to the smallest total window power over frequency) is about 83,
against 3.5 for the dual scheme (4.9 against 4.4 at `bands_per_octave = 2`).

In `dyadic_complex`, positive and negative frequencies are split into different
bands (for `N = 16`: `+1`, `+2…+3`, `+4…+7`, but `−1`, `−2`, `−3…−4`, `−5…−8`). This
follows the reference implementation. It means `z` and `conj(z)` do not give
mirrored coefficients, so take care when comparing `+f` with `−f`.

No offset band can be centred on Nyquist (it would need bins above `N/2`), so in
`dyadic_dual_real` the upper half of the top dyadic band is covered by that band
alone. Its window shape is the `top_window` option:

- `"wide"` *(default)*: the same Gaussian peak, widened so the gain at both band
  edges is 0.63. This lifts the frame's lower bound to that of the rest of the
  frame (condition number about 3.5 instead of 84 at `N = 1024`,
  `bands_per_octave = 1`), and being symmetric it adds almost no ringing to the
  band's time response. At `bands_per_octave >= 2` the plain Gaussian is already
  this wide, so nothing changes; the `"matched"` window is always widened.
- `"gaussian"`: the plain Gaussian every other band uses (the default before
  this option existed); content near Nyquist is attenuated to about 0.11.
- `"flat"`: the plain Gaussian held at its peak value up to Nyquist. It also
  conditions the frame, but the step where the band's FFT wraps makes the band's
  time response ring.

`nyquist_flat_top=True` is a deprecated alias for `top_window="flat"`.

The real schemes' dyadic cover is `[0,1), [1,2), [2,4), …, [N/4, N/2)` plus the
Nyquist bin `N/2` as its own width-1 band (exact, like DC), so every band width
is a power of two and every per-band inverse FFT is radix-2.

### Bands per octave

Both real schemes take a `bands_per_octave` option (a power of two: `1, 2, 4, …`,
default `1`) that subdivides each dyadic octave into that many frequency
sub-bands (Python, MATLAB, and the C ABI via `gaussogram_create_ex`). This
**rotates the time/frequency trade-off** — finer frequency
resolution, coarser time resolution — at a *constant* coefficient count: because
a band's width is both its frequency extent and its number of time samples,
splitting an octave conserves the total, so `dyadic_real` stays `N/2 + 1` and
`dyadic_dual_real` stays `N − 1` for **every** value. Subdivision keeps the
critically-sampled `dyadic_real` cover a disjoint integer partition, so it
remains exactly invertible. Running a few values (e.g. `1, 2, 4`) builds a
complementary multiresolution picture for far less data than a dense
`N × N/2` spectrogram.

The default `dyadic_dual_real` scheme (`N − 1 = 511` coefficients here) at
`bands_per_octave = 1, 2, 4` — an impulse, three staggered tones, and a chirp.
Every panel stores the signal in the **same 511 coefficients**; raising
`bands_per_octave` only trades time resolution for frequency resolution (the
impulse ridge widens; the tones and chirp sharpen in frequency):

![bands_per_octave on the dyadic_dual_real scheme](reports/figures/bpo_dyadic_dual_real.png)

The default Gaussian does not narrow as the bands do, so at
`bands_per_octave >= 2` the band edges cut it off and the time response rings.
`window_type="matched"` keeps the same shape for every value. The table gives the
fraction of an impulse's energy that lands more than two samples away from it in
the band (`N = 1024`, worst band of the octave `[N/8, N/4)`, averaged over impulse
positions):

| `bands_per_octave` | `"gaussian"` | `"matched"` |
|---:|---:|---:|
| 1 | 0.13% | 0.18% |
| 2 | 2.80% | 0.18% |
| 4 | 4.38% | 0.18% |
| 8 | 4.61% | 0.18% |

Use it with `dyadic_dual_real`, whose offset bands cover the sub-band edges. With
`dyadic_real` alone, a matched window attenuates tones at every sub-band edge (to a
gain of about 0.14), and the inverse amplifies edits there.

See [`reports/bands_per_octave.md`](reports/bands_per_octave.md) for the full
write-up (including the invertible `dyadic_real` version).

### Phase convention

Magnitudes need no care, and neither does any phase comparison at the *same*
coefficient, such as phase locking across trials or the phase difference between
two channels. To compare phase across time or between bands, use
`coefficient_phase` instead of taking the angle of the coefficients directly.

Phase only has a meaning against a reference. The stored coefficients use each
band's **lower edge** `lo`, because that is what the per-band inverse FFT gives.
Sample `j` of a band of width `w` sits at time `t = j·N/w` and is stored as

```
stored = relative · exp(−2πi · lo · t / N)
```

`coefficient_phase` converts this to one of two standard conventions:

| `reference` | phase means | typical use |
|---|---|---|
| `"relative"` *(default)* | position in the cycle at that moment (0 at a peak, ±π at a trough), as for the Hilbert transform and complex wavelets | phase-amplitude coupling, spike-phase relationships, peak/trough questions |
| `"absolute"` | phase against a cosine at the band centre with its peak at sample 0, as in the S-transform; constant for a steady tone at the centre | phase stability over time, frequency within a band |

They carry the same information: `absolute = relative − 2π·f·t/N` for a band
centred on bin `f`. In the real schemes, the stored value is the absolute one
with alternating signs, `(−1)^j`, so the raw angle of a steady band-centre tone
flips by π at every sample.

`coefficient_phase` returns angles for analysis. Always pass the stored
coefficients to the inverse.

## Install & quick start

Build the native extension into the project environment with
[uv](https://docs.astral.sh/uv/) (needs a Rust toolchain; uv builds it in
release mode through the [maturin](https://www.maturin.rs/) build backend):

```bash
uv sync --all-extras --reinstall-package gaussogram
```

This installs into the project's `.venv`. Run Python there with
`uv run --no-sync python …` (or activate `.venv` first), not a separate
system or conda interpreter, which would not see the built extension.

```python
import numpy as np
import gaussogram as g

x = np.cos(2 * np.pi * 64 * np.arange(512) / 512)   # a tone

c = g.gft1d_real(x)                  # default dyadic_dual_real -> N-1 coeffs
grid = g.to_grid(c, len(x))          # (N/2+1, N) magnitude image for plotting
xr = g.inverse_real(c)               # frame inverse: ~exact, least-squares if c is edited

# Critically sampled scheme + round trip
coeffs = g.gft1d_real(x, scheme="dyadic_real")
recon = g.inverse_real(coeffs)       # ~exact

# Sub-octave resolution: 2 bands/octave, still N/2+1 coeffs, still invertible
fine = g.gft1d_real(x, scheme="dyadic_real", bands_per_octave=2)
recon2 = g.inverse_real(fine, bands_per_octave=2)   # ~exact

# Reusable handle (builds FFT plans + scratch once; best for tight loops)
h = g.Gaussogram1d(512, scheme="dyadic_real")
c = h.forward(x); xr = h.inverse(c)

# Many segments at once: rows of a C-contiguous (count, N) array, in parallel
C = h.forward_batch(np.random.randn(100, 512))   # (100, N/2+1)
```

### Real recordings

The transform needs a power-of-two length and treats the signal as circular, so
the end of a record wraps round to its start. For real data, pad first and then
ignore the coefficients that the edges affect:

```python
fs = 1000.0                                       # sampling rate, Hz
p = g.pad_signal(x, min_pad=100, detrend="linear")   # any length -> power of two
c = g.gft1d_real(p.x)

geo = g.coefficient_geometry(p.n, fs=fs, start=p.start)   # seconds and Hz
ok = g.coefficient_valid(p.n, p.start, p.length)          # False near the edges
psd = g.coefficient_power(c, p.n, fs=fs)                  # signal² / Hz

xr = p.restore(g.inverse_real(c))                 # original samples, trend added back
```

### Python API

- `gft1d_real(x, scheme=…, window_type=…, top_window=…, bands_per_octave=…)` — forward GFT of a real signal. `top_window` (`"wide"` default, `"gaussian"`, `"flat"`) shapes the top band of `dyadic_dual_real` (see *Transforms / schemes*). The old `nyquist_flat_top=True` still works as a deprecated alias for `"flat"` (with a `DeprecationWarning`).
- `gft1d(z, …)` — forward GFT of a complex signal (`dyadic_complex`).
- `inverse_real(coeffs, …, bands_per_octave=…, scheme=None, top_window=…)` — inverse of a real scheme: exact for `dyadic_real`, least-squares (canonical dual) frame inverse for `dyadic_dual_real`. `scheme=None` infers it from the length (`N/2+1` vs `N−1`); the other options must match the forward call.
- `Gaussogram1d(n, …, top_window=…, bands_per_octave=…)` — reusable engine handle:
  `.forward(x, out=None)`, `.forward_batch(X, out=None)` (rows of a
  C-contiguous `(count, N)` array, parallel across rows), `.inverse(c)`.
  One handle per thread; the free functions are thread-safe.
- `scheme_bands(n, …)` / `output_len(n, …)` — per-band geometry (`BandLayout`) and packed length.
- `coefficient_phase(coeffs, n, reference="relative", …)` — phase in radians against
  a stated reference, `"relative"` or `"absolute"` (see *Phase convention*).
- `pad_signal(x, min_pad=0, mode="reflect", detrend=None)` — pad real signals of
  any length to a power of two. Returns a `PaddedSignal` (`x`, `start`, `length`,
  `trend`, `n`, `.restore(y)`).
- `coefficient_valid(n, start, length, tol=0.01, …)` — mask of the coefficients
  that do not depend on the record's edges (like a wavelet cone of influence).
- `coefficient_power(coeffs, n, fs=1.0, scaling="density", …)` — calibrated
  one-sided power: `"density"` (signal²/Hz) or `"spectrum"` (signal², `A²/2` for a
  sinusoid at a band centre).
- `partitions(n)` / `real_partitions(n)` — legacy partition boundaries.
- `to_grid(coeffs, n, …)` — render packed coefficients to an image, `(N/2+1, N)`
  by default or `(n_freq, n_time)` (use a screen-sized shape for long signals:
  the full grid is 16 GiB at N = 2^16). Display options:
  - `interp` — time-axis resampling (`"linear"`, `"nearest"`).
  - `interp_freq` — frequency-axis placement (`"block"`, `"linear"`, `"gauss"`).
  - `normalize` — per-band brightness (`"none"`, `"width"` L1, `"energy"` L2).
  - `smooth` — optional Gaussian blur of the assembled grid.
- `coefficient_geometry(n, …)` / `coefficient_adjacency(n, …)` — **basis
  geometry for downstream models** (signal-independent). The first gives each
  coefficient's time-frequency tile (`time`, `freq`, `dt`, `df`, `level` octave
  index, `sub` within-octave rank, `tiling`, …) as positional features, in samples
  and bins or, with `fs=`, in seconds and Hz; the
  second gives a sparse neighbourhood
  graph (`time` / `band` / `dual` edges) for GNNs, graph-Laplacian smoothness, or
  structured-sparsity groups — letting a model use the packed ~N vector natively
  without densifying it to a grid. Cross-band edges join coefficients whose
  time tiles overlap. The Nyquist coefficient has no edges, because it spans the
  whole record and would connect every top-band coefficient. The graph does not wrap from the end of the record to
  its start unless you pass `circular=True`. `to_sparse_adjacency(adj, n, …)` converts that
  graph to a sparse matrix for cluster-based statistics (MNE/FieldTrip
  permutation clustering, TFCE) or `scipy` connected components.

### MATLAB API

Run `build_mex` once in `matlab/` (needs cargo and a MEX C++ compiler), then
add `matlab/` to the path. Options are name-value pairs (`'scheme'`,
`'window'`, `'top_window'`, `'bands_per_octave'`) with the Python
defaults (`'nyquist_flat_top'` is kept as a deprecated alias for
`'top_window', 'flat'`); outputs are column vectors.

```matlab
c = gaussogram(x);                                        % N-1 coeffs (dyadic_dual_real)
xr = gaussogram_inverse_real(c);                          % frame inverse (scheme from length)
c = gaussogram(x, 'scheme', 'dyadic_real', 'bands_per_octave', 2);
xr = gaussogram_inverse_real(c, 'bands_per_octave', 2);   % ~exact
eng = Gaussogram1d(512, 'scheme', 'dyadic_real');         % reusable engine
C = eng.forward(X);  xr = eng.inverse(C(:, 1));           % X is N x count
grid = gaussogram_to_grid(c, 512, 'scheme', 'dyadic_real', 'bands_per_octave', 2);
```

- `gaussogram(x, …)` — forward GFT; `x` an N-vector or an `N x count` matrix of
  segments. Real input for the real schemes, complex for `'dyadic_complex'`.
- `gaussogram_inverse_real(c, …)` — inverse of a real scheme: exact for
  `dyadic_real`, least-squares frame inverse for `dyadic_dual_real`. `'scheme'`
  defaults to inferring it from the length (`N/2+1` vs `N−1`); `'window'`,
  `'bands_per_octave'` and `'top_window'` must match the forward call.
- `Gaussogram1d(n, …)` — reusable engine: `.forward(x)` (vector or batch
  matrix), `.inverse(c)` for both real schemes.
- `gaussogram_coefficient_phase(c, n, 'reference', r, …)` — phase in radians,
  `'relative'` (default) or `'absolute'`, as in Python.
- `gaussogram_pad_signal`, `gaussogram_unpad_signal`,
  `gaussogram_coefficient_valid`, `gaussogram_coefficient_power` — helpers for real
  recordings, as in Python (`gaussogram_coefficient_geometry` takes `'fs'` and
  `'start'`).
- `gaussogram_scheme_bands`, `gaussogram_output_len`, `gaussogram_partitions`,
  `gaussogram_to_grid` — as in Python.
- `gaussogram_coefficient_geometry`, `gaussogram_coefficient_adjacency`
  (`'circular'`, default false), `gaussogram_to_sparse_adjacency` — the Python
  geometry / graph helpers, returning structs and a MATLAB `sparse` matrix.
  Edge and band indices are **1-based** (Python's + 1); `edge_type`, `tiling`,
  `sub` and `level` keep the Python values.

Python inputs are validated strictly (1-D, C-contiguous, exact dtype) — no silent
copies/casts. Built engines (windows + FFT plans) are cached process-wide (a few
recent configurations), so repeated free-function calls do not rebuild them.

Batch transforms (`forward_batch` in Python, an `N x count` matrix in MATLAB)
use a rayon thread pool with one thread per CPU by default. Set the
`RAYON_NUM_THREADS` environment variable before the first transform to change
that, e.g. to `1` inside MATLAB `parfor` workers or other process pools to avoid
oversubscription.

## Architecture

A Cargo workspace with one pure-Rust core and two thin interface crates:

```
crates/
  gaussogram-core/   pure Rust, no FFI, no NumPy — the algorithm
  gaussogram-py/     PyO3 + numpy bindings -> the `gaussogram._native` module
  gaussogram-ffi/    C ABI shim for MATLAB / other C callers
python/gaussogram/   NumPy-friendly wrappers (validation, to_grid display)
matlab/              MATLAB (.m) wrappers + MEX over the C ABI
```

### Core (`gaussogram-core`)

The design principle is **scheme-as-data**: a `Scheme` is just a list of `Band`s
(which spectrum slice maps to which output range) plus a parallel list of
`Window`s (per-band frequency-domain tapers). The `Gaussogram1d` engine walks
that data with **no per-scheme branching in the hot loop** — adding a scheme is a
data change, not new control flow.

- `scheme.rs` — `Band` / `Window` / `Scheme` and the scheme constructors.
- `window.rs` — frequency-domain Gaussian/box window screens.
- `engine.rs` — the transform engine; reusable `Scratch` (`alloc_scratch` +
  `forward_with` / `inverse_with`) so plans and buffers are built once and reused
  across calls; `forward_batch` for parallel batches.
- `fft.rs` — FFTs sit behind the `FftBackend` trait; the default backend is
  `rustfft` / `realfft` (feature `fft-rustfft`).
- `error.rs` — error type plus integer status codes shared with the C ABI.

### Interfaces

- **Python** (`gaussogram-py`, built with maturin as `gaussogram._native`):
  zero-copy NumPy access, releases the GIL during compute, exposes the free
  functions and the `Gaussogram1d` class. The user-facing wrappers live in
  `python/gaussogram/_api.py`.
- **C / MATLAB** (`gaussogram-ffi`): a C ABI shim that never lets a panic cross
  the boundary (`catch_unwind`) and reports errors as integer status codes; the
  MATLAB MEX and `.m` wrappers in `matlab/` call it.

## Repository layout

- `scripts/` — runnable demos (Jupyter `# %%` cell scripts): gaussograms of
  tones/chirps/impulses, interpolation and tiling illustrations, and
  `compare_existing.py`, which situates the transform against `pywt`, `dtcwt`,
  `nsgt`, and `ssqueezepy` (CWT / synchrosqueezing / STFT).
- `reports/` — a short write-up of the Python investigations (dead-zone fixes
  and a comparison against `pywt` / `dtcwt` / `nsgt` / `ssqueezepy`) with figures;
  regenerate via `uv run --no-sync python scripts/make_report.py`.
- `golden/` — golden vectors (generated from the reference) for parity tests.
- `extern/fst-uofc` — the reference library (a local checkout / symlink).
- `RUST_PORT_SPEC.md` — the porting specification.

## Runtime benchmarks

Compare Gaussogram settings against discrete/continuous wavelets, the full
standard Stockwell transform, and STFT with reproducible timing and output-size
reports. Setup, reusable handles, one-shot calls, and optional display costs are
measured separately. See [benchmark instructions](benchmarks/README.md).

```bash
uv run --no-sync python benchmarks/run.py --preset quick
uv run --no-sync python benchmarks/report.py reports/benchmarks/latest/results.json
```

## Tests

```bash
cargo test                                                # Rust core
uv sync --all-extras --reinstall-package gaussogram       # rebuild the extension
uv run --no-sync pytest python                            # Python
```

## License

**GPL-3.0** (with additional terms). gaussogram is a derivative work — a Rust
port — of [fst-uofc](https://github.com/robince/fst-uofc), which is GPL-3.0 with
§7 additional terms (attribution, warranty/liability disclaimers, no-trademark,
indemnification). Because the original is GPL-3.0, this port is too; the upstream
copyright and additional terms are retained. See [`LICENSE`](LICENSE) for the GPL
text and [`NOTICE`](NOTICE) for the attribution and additional terms.

Upstream FST is © 2010 UTI Limited Partnership (original authors: R. A. Brown,
M. L. Lauzon, R. Frayne). A non-free license is available separately from UTI.
