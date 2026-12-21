function test_records()
%TEST_RECORDS  Tests for the real-recording helpers (padding, edge mask,
%   calibrated power, physical units).
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));

% Padding round trip for awkward lengths, modes and detrending.
rng(0);
for len = [2 5 100 256 1000]
    for mode = {'reflect', 'zero'}
        for detrend = {'none', 'constant', 'linear'}
            x = randn(len, 2) + 3 + 0.1 * (0:len - 1).';
            p = gaussogram_pad_signal(x, 'min_pad', 7, 'mode', mode{1}, 'detrend', detrend{1});
            assert(p.n == 2^nextpow2(p.n) && p.start >= 7 && p.n - p.start - p.length >= 7);
            assert(max(abs(gaussogram_unpad_signal(p.x, p) - x), [], 'all') < 1e-10);
        end
    end
end
p = gaussogram_pad_signal(0:4);
assert(isequal(p.x.', [1 0 1 2 3 4 3 2]), 'reflect should match numpy');

% Parity with Python: weighted sums of the padded signal, the mask and both
% power scalings. Columns: options, number valid, sum(k .* valid),
% sum(k .* density at fs = 250), sum(k .* spectrum).
t = (0:299).';
p = gaussogram_pad_signal(sin(0.37 * t.^1.1) + 0.01 * t, 'min_pad', 20, 'detrend', 'linear');
assert(p.n == 512 && p.start == 106);
close_to = @(a, b) abs(a - b) <= 1e-8 * max(1, abs(b));
assert(close_to(sum(p.x .* (1:p.n).'), 456.31079353659015), 'padded signal differs from Python');
ref = { ...
    {{}, 251, 66414, 624.5151206282667, 5302.985437226753}, ...
    {{'scheme', 'dyadic_real', 'bands_per_octave', 2}, 83, 13199, 59.00432831663759, 363.88482413073336}, ...
    {{'window', 'box'}, 154, 44845, 442.07815534882087, 12670.356344715252}, ...
    {{'bands_per_octave', 4}, 41, 13110, 478.1822898076973, 2054.9758506934413} ...
    };
for r = 1:numel(ref)
    [args, nv, sv, sd, ss] = ref{r}{:};
    c = gaussogram(p.x, args{:});
    k = (1:numel(c)).';
    v = gaussogram_coefficient_valid(p.n, 'start', p.start, 'length', p.length, args{:});
    assert(nnz(v) == nv && sum(k .* v) == sv, 'mask differs from Python');
    d = gaussogram_coefficient_power(c, p.n, 'fs', 250, args{:});
    s = gaussogram_coefficient_power(c, p.n, 'scaling', 'spectrum', args{:});
    assert(close_to(sum(k .* d), sd) && close_to(sum(k .* s), ss), 'power differs from Python');
end

% Physical units.
g0 = gaussogram_coefficient_geometry(256);
g1 = gaussogram_coefficient_geometry(256, 'fs', 500, 'start', 20);
assert(max(abs(g1.time - (g0.time - 20) / 500)) < 1e-12);
assert(max(abs(g1.freq - g0.freq * 500 / 256)) < 1e-9);
assert(max(abs(g1.dt .* g1.df - 1)) < 1e-12 && isequal(g0.level, g1.level));

bad = {@() gaussogram_pad_signal([1 NaN 2]), @() gaussogram_pad_signal(1:4, 'mode', 'wrap'), ...
    @() gaussogram_coefficient_valid(64, 'start', 10, 'length', 64), ...
    @() gaussogram_coefficient_power(zeros(63, 1), 64, 'scaling', 'psd'), ...
    @() gaussogram_coefficient_geometry(64, 'fs', -1)};
for k = 1:numel(bad)
    threw = false;
    try
        bad{k}();
    catch err
        threw = startsWith(err.identifier, 'gaussogram:');
    end
    assert(threw, 'invalid arguments should be rejected');
end
fprintf('test_records passed.\n');
end
