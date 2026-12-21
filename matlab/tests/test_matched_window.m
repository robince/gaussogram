function test_matched_window()
%TEST_MATCHED_WINDOW  Tests for 'window', 'matched'.
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));

rng(0);
n = 256;
x = randn(n, 1);
for scheme = {'dyadic_real', 'dyadic_dual_real'}
    for bpo = [1 2 4]
        args = {'scheme', scheme{1}, 'window', 'matched', 'bands_per_octave', bpo};
        c = gaussogram(x, args{:});
        assert(max(abs(gaussogram_inverse_real(c, args{:}) - x)) < 1e-11, 'round trip');
        eng = Gaussogram1d(n, args{:});
        assert(isequal(eng.forward(x), c), 'engine should match the function');
        delete(eng);
    end
end

% Each band's screen is a Gaussian with sigma = width / 4 (the top band is
% widened by the default top window).
bpo = 2;
delta = zeros(n, 1);
delta(1) = 1;
args = {'window', 'matched', 'bands_per_octave', bpo};
cd_ = gaussogram(delta, args{:});
c = gaussogram(x, args{:});
b = gaussogram_scheme_bands(n, args{:});
num = zeros(n / 2 + 1, 1);
den = num;
for k = 1:numel(b.width)
    w = b.width(k);
    idx = b.out_off(k) + (1:w);
    screen = real(fft(cd_(idx)));
    if w > 1
        sigma = w / 4;
        if b.src_hi(k) == n / 2
            sigma = (w / 2) / sqrt(2 * log(1 / 0.63));
        end
        want = exp(-((0:w - 1).' - w / 2).^2 / (2 * sigma^2));
        assert(max(abs(screen - want)) < 1e-12, 'matched screen shape');
    end
    r = b.src_lo(k) + (1:w);
    num(r) = num(r) + screen * abs(c(idx(1)));
    den(r) = den(r) + screen;
end
grid = gaussogram_to_grid(c, n, args{:}, 'interp_freq', 'gauss');
assert(max(abs(grid(:, 1) - num ./ den)) < 1e-9, 'gauss grid should use the matched window');
fprintf('test_matched_window passed.\n');
end
