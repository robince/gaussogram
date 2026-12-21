function valid = gaussogram_coefficient_valid(n, varargin)
%GAUSSOGRAM_COEFFICIENT_VALID  Coefficients that do not depend on the record's edges.
%   valid = GAUSSOGRAM_COEFFICIENT_VALID(n)
%   valid = GAUSSOGRAM_COEFFICIENT_VALID(n, 'start', s0, 'length', len, ...
%               'tol', tol, 'scheme', s, 'window', w, 'top_window', t, ...
%               'bands_per_octave', b)
%
%   Logical output_len x 1 mask, the counterpart of a wavelet transform's cone
%   of influence. A coefficient is valid if at least 1 - tol (default tol 0.01)
%   of the energy of its time response lies inside the recorded samples. Windows
%   that ring ('box', or 'gaussian' at high 'bands_per_octave') lose more
%   coefficients. Width-1 bands, including DC and Nyquist, are never valid.
%
%   'start' (0-based) and 'length' are the fields of GAUSSOGRAM_PAD_SIGNAL; the
%   defaults describe an unpadded record. The other options must match the
%   forward transform. Port of the Python gaussogram.coefficient_valid.
[o, rest] = gaussogram_take_opts(struct('start', 0, 'length', [], 'tol', 0.01), varargin{:});
opts = gaussogram_parse_opts(rest{:});
n = double(n);
len = o.length;
if isempty(len)
    len = n - o.start;
end
if o.start < 0 || len < 1 || o.start + len > n
    error('gaussogram:record', 'The record must lie inside the n samples.');
end
if ~(o.tol > 0 && o.tol < 1)
    error('gaussogram:tol', 'tol must be between 0 and 1.');
end
[bands, screens, total] = gaussogram_band_screens(n, opts);
valid = false(total, 1);
for b = 1:numel(bands.width)
    w = bands.width(b);
    if w == 1
        continue;   % constant over the whole record
    end
    % Interpolate the time response between the band's own samples, and fold
    % +t and -t together: energy at distance k*n/m, k = 0..m/2.
    m = 8 * w;
    energy = abs(ifft(screens{b}, m)).^2;
    folded = energy(1:m / 2 + 1);
    folded(2:m / 2) = folded(2:m / 2) + energy(m:-1:m / 2 + 2);
    outside = 1 - cumsum(folded) / sum(folded);
    reach = (find(outside <= o.tol, 1) - 1) * n / m;
    t = (0:w - 1).' * (n / w);
    valid(bands.out_off(b) + (1:w)) = t - reach >= o.start & t + reach <= o.start + len - 1;
end
end
