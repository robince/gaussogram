function test_coefficient_phase()
%TEST_COEFFICIENT_PHASE  Tests for GAUSSOGRAM_COEFFICIENT_PHASE.
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));

n = 1024;
phi = 0.7;
geo = gaussogram_coefficient_geometry(n);
wrap = @(a) angle(exp(1i * a));
for c = [96 64; 0 1]            % [centre bin; tiling]
    x = cos(2 * pi * c(1) * (0:n - 1).' / n + phi);
    coeffs = gaussogram(x);
    s = geo.freq == c(1) & geo.tiling == c(2);
    a = gaussogram_coefficient_phase(coeffs, n, 'reference', 'absolute');
    r = gaussogram_coefficient_phase(coeffs, n);
    assert(max(abs(a(s) - phi)) < 1e-9, 'absolute phase of a steady tone should be constant');
    assert(max(abs(wrap(r(s) - 2 * pi * c(1) * geo.time(s) / n - phi))) < 1e-9, ...
        'relative phase should follow the cycle');
end

% The two references differ by the known ramp, for every scheme and a batch.
rng(0);
for scheme = {'dyadic_real', 'dyadic_dual_real', 'dyadic_complex'}
    X = randn(n, 3);
    C = gaussogram(X, 'scheme', scheme{1});
    geo = gaussogram_coefficient_geometry(n, 'scheme', scheme{1});
    a = gaussogram_coefficient_phase(C, n, 'reference', 'absolute', 'scheme', scheme{1});
    r = gaussogram_coefficient_phase(C, n, 'scheme', scheme{1});
    assert(isequal(size(a), size(C)));
    assert(max(abs(wrap(r - a - 2 * pi * geo.freq .* geo.time / n)), [], 'all') < 1e-8);
    row = gaussogram_coefficient_phase(C(:, 1).', n, 'scheme', scheme{1});
    assert(isequal(row.', r(:, 1)), 'a row vector should give the same phases');
end

threw = false;
try
    gaussogram_coefficient_phase(C, n, 'scheme', 'dyadic_complex', 'reference', 'raw');
catch err
    threw = strcmp(err.identifier, 'gaussogram:reference');
end
assert(threw, 'an unknown reference should be rejected');
fprintf('test_coefficient_phase passed.\n');
end
