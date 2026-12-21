function power = gaussogram_coefficient_power(coeffs, n, varargin)
%GAUSSOGRAM_COEFFICIENT_POWER  Calibrated one-sided power of packed coefficients.
%   power = GAUSSOGRAM_COEFFICIENT_POWER(coeffs, n)
%   power = GAUSSOGRAM_COEFFICIENT_POWER(coeffs, n, 'fs', fs, 'scaling', sc, ...
%               'scheme', s, 'window', w, 'top_window', t, 'bands_per_octave', b)
%
%   Raw abs(coeffs).^2 depends on each band's width and window. This removes
%   that dependence. 'scaling' is one of:
%     'density'  (default) - power spectral density, signal^2 / Hz. White noise
%                of variance s^2 averages 2*s^2/fs in every band (half that at
%                DC and Nyquist).
%     'spectrum' - power, signal^2. A sinusoid of amplitude A at a band's centre
%                gives A^2/2; off-centre tones read lower.
%   coeffs is output_len x count; n is the transform length (after padding) and
%   'fs' the sampling rate in Hz (default 1). Real schemes only. The two tilings
%   of 'dyadic_dual_real' overlap, so do not sum over both to get total power.
%   Port of the Python gaussogram.coefficient_power.
[o, rest] = gaussogram_take_opts(struct('fs', 1, 'scaling', 'density'), varargin{:});
opts = gaussogram_parse_opts(rest{:});
if strcmpi(opts.scheme, 'dyadic_complex')
    error('gaussogram:scheme', 'gaussogram_coefficient_power supports the real schemes only.');
end
if ~any(strcmp(string(o.scaling), ["density", "spectrum"]))
    error('gaussogram:scaling', "scaling must be 'density' or 'spectrum'.");
end
fs = gaussogram_check_fs(o.fs);
n = double(n);
[bands, screens, total] = gaussogram_band_screens(n, opts);
if size(coeffs, 1) ~= total
    error('gaussogram:coeffsLen', 'coeffs must have %d rows for this scheme and n.', total);
end
factor = zeros(total, 1);
for b = 1:numel(bands.width)
    w = bands.width(b);
    sides = 2 - (bands.src_lo(b) == 0 || bands.src_lo(b) == n / 2);
    if strcmp(string(o.scaling), "density")
        f = sides * w^2 / (n * fs * sum(screens{b}.^2));
    else
        f = sides * (w / n)^2;
    end
    factor(bands.out_off(b) + (1:w)) = f;
end
power = abs(coeffs).^2 .* factor;
end
