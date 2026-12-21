function phase = gaussogram_coefficient_phase(coeffs, n, varargin)
%GAUSSOGRAM_COEFFICIENT_PHASE  Phase of packed coefficients against a stated reference.
%   phase = GAUSSOGRAM_COEFFICIENT_PHASE(coeffs, n)
%   phase = GAUSSOGRAM_COEFFICIENT_PHASE(coeffs, n, 'reference', r, ...
%               'scheme', s, 'window', w, 'top_window', t, 'bands_per_octave', b)
%
%   Returns radians in [-pi, pi], the same size as coeffs. Use this rather than
%   angle(coeffs) to compare phase across time or between bands. The stored
%   coefficients are referenced to the lower edge of each band, so their raw
%   angle has no single physical meaning: for a steady tone at a band's centre
%   it flips by pi at every sample.
%
%   coeffs is the output of GAUSSOGRAM: an output_len x count matrix, or a
%   vector of output_len coefficients. The scheme/window options must match
%   the forward transform.
%
%   'reference':
%     'relative' (default) - position in the cycle at the coefficient's own
%                time, 0 at a peak and +/-pi at a trough. The convention of the
%                analytic (Hilbert) signal and of complex wavelets.
%     'absolute' - phase against a cosine at the band's centre frequency whose
%                peak is at time 0. Constant over time for a tone at the
%                centre. The convention of the S-transform.
%   For band centre f (bins) and time t (samples, 0-based),
%   absolute = relative - 2*pi*f*t/n (mod 2*pi).
%
%   The result is for analysis only: GAUSSOGRAM_INVERSE_REAL takes the stored
%   coefficients. Port of the Python gaussogram.coefficient_phase.
%
%   See also GAUSSOGRAM, GAUSSOGRAM_COEFFICIENT_GEOMETRY.

reference = 'relative';
rest = {};
k = 1;
while k <= numel(varargin)
    name = varargin{k};
    if (ischar(name) || isstring(name)) && strcmpi(name, 'reference')
        if k == numel(varargin)
            error('gaussogram:reference', "'reference' needs a value.");
        end
        reference = varargin{k + 1};
        k = k + 2;
    else
        rest{end + 1} = name; %#ok<AGROW>
        k = k + 1;
    end
end
if ~(ischar(reference) || isstring(reference)) || ...
        ~any(strcmp(string(reference), ["relative", "absolute"]))
    error('gaussogram:reference', "reference must be 'relative' or 'absolute'.");
end
opts = gaussogram_parse_opts(rest{:});
bands = gaussogram_scheme_bands(n, 'scheme', opts.scheme, 'window', opts.window, ...
    'top_window', opts.top_window, 'bands_per_octave', opts.bands_per_octave);
n = double(n);
total = max(bands.out_off + bands.width);
if ~isfloat(coeffs) || ~ismatrix(coeffs)
    error('gaussogram:coeffs', 'coeffs must be a floating-point vector or matrix.');
end
is_row = isrow(coeffs) && numel(coeffs) == total;
if ~is_row && size(coeffs, 1) ~= total
    error('gaussogram:coeffsLen', ...
        'coeffs must have %d rows for this scheme and n.', total);
end

b_freq = gaussogram_band_freq_tiling(bands, n, opts.scheme);
if strcmp(string(reference), "relative")
    shift = bands.src_lo;
else
    shift = bands.src_lo - b_freq;
end
% Sample j of a band [lo, lo + w) sits at time j*n/w and is stored as
% relative * exp(-2*pi*i*lo*j/w). Reduce the turns mod w (exact integers).
turns = zeros(total, 1);
for b = 1:numel(bands.width)
    w = bands.width(b);
    j = (0:(w - 1)).';
    turns(bands.out_off(b) + j + 1) = mod(shift(b) * j, w) / w;
end
if is_row
    turns = turns.';
end
phase = angle(coeffs .* exp(2i * pi * turns));
end
