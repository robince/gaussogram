function p = gaussogram_pad_signal(x, varargin)
%GAUSSOGRAM_PAD_SIGNAL  Pad real signals of any length to a power of two.
%   p = GAUSSOGRAM_PAD_SIGNAL(x)
%   p = GAUSSOGRAM_PAD_SIGNAL(x, 'min_pad', m, 'mode', mode, 'detrend', d)
%
%   The transform needs a power-of-two length and treats the signal as
%   circular, so activity at one end of the record leaks into the other and a
%   jump between the two ends looks like a broadband event. Padding separates
%   the ends. Use GAUSSOGRAM_COEFFICIENT_VALID afterwards to find the
%   coefficients that the padding does not affect.
%
%   x is a real vector, or a matrix whose columns are signals. Options:
%     'min_pad' - least number of samples to add at EACH end (default 0). The
%                 length is then rounded up to a power of two (at least 8). With
%                 0, a power-of-two length is not padded at all.
%     'mode'    - 'reflect' (default) mirrors the signal about its end samples;
%                 'zero' pads with zeros.
%     'detrend' - 'none' (default), 'constant' (remove the mean) or 'linear'
%                 (remove the least-squares line), before padding.
%
%   Returns a struct: x (n x count padded signals), n (transform length),
%   start (0-BASED index of the first original sample, for the 'start' options
%   and GAUSSOGRAM_COEFFICIENT_VALID), length, and trend (what was removed).
%   GAUSSOGRAM_UNPAD_SIGNAL reverses it. Port of the Python gaussogram.pad_signal.
%
%   See also GAUSSOGRAM_UNPAD_SIGNAL, GAUSSOGRAM_COEFFICIENT_VALID.
[o, rest] = gaussogram_take_opts( ...
    struct('min_pad', 0, 'mode', 'reflect', 'detrend', 'none'), varargin{:});
if ~isempty(rest)
    error('gaussogram:options', 'Unknown gaussogram_pad_signal option.');
end
if ~(isnumeric(x) && isreal(x) && ismatrix(x))
    error('gaussogram:signal', 'x must be a real vector or matrix.');
end
x = double(full(x));
if isrow(x)
    x = x.';
end
len = size(x, 1);
if len < 2 || ~all(isfinite(x(:)))
    error('gaussogram:signal', 'x needs at least 2 samples, all finite.');
end
m = o.min_pad;
if ~(isnumeric(m) && isscalar(m) && isfinite(m) && m >= 0 && m == floor(m))
    error('gaussogram:min_pad', 'min_pad must be a non-negative integer.');
end
if ~any(strcmp(string(o.mode), ["reflect", "zero"]))
    error('gaussogram:mode', "mode must be 'reflect' or 'zero'.");
end

switch char(string(o.detrend))
    case 'none'
        trend = zeros(size(x));
    case 'constant'
        trend = repmat(mean(x, 1), len, 1);
    case 'linear'
        t = (0:len - 1).' - (len - 1) / 2;
        trend = mean(x, 1) + t * ((t.' * x) / (t.' * t));
    otherwise
        error('gaussogram:detrend', "detrend must be 'none', 'constant' or 'linear'.");
end

n = 8;
while n < len + 2 * double(m)
    n = 2 * n;
end
start = floor((n - len) / 2);
y = x - trend;
if strcmp(string(o.mode), "zero")
    padded = zeros(n, size(x, 2));
    padded(start + (1:len), :) = y;
else
    % Mirror about the end samples (period 2*(len - 1)), like numpy 'reflect'.
    period = 2 * (len - 1);
    idx = mod((0:n - 1) - start, period);
    idx = min(idx, period - idx);
    padded = y(idx + 1, :);
end
p = struct('x', padded, 'n', n, 'start', start, 'length', len, 'trend', trend);
end
