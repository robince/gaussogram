function test_graph_display_fixes()
%TEST_GRAPH_DISPLAY_FIXES  Nyquist edges, box rendering, complex band centres.
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));

n = 256;
for scheme = {'dyadic_real', 'dyadic_dual_real'}
    geo = gaussogram_coefficient_geometry(n, 'scheme', scheme{1});
    adj = gaussogram_coefficient_adjacency(n, 'scheme', scheme{1});
    degree = accumarray(adj.edge_index(:), 1, [numel(geo.freq), 1]);
    nyquist = geo.freq == n / 2;
    assert(all(degree(nyquist) == 0) && all(degree(~nyquist) > 0) && max(degree) < 20, ...
        'only the Nyquist coefficient should be isolated, and there should be no hub');
end

geo = gaussogram_coefficient_geometry(16, 'scheme', 'dyadic_complex');
assert(isequal(unique(geo.freq).', [-7 -4 -2 -1 0 1 3 6]), ...
    'complex band centres should be the window peaks');

c = gaussogram(randn(n, 1), 'window', 'box');
grid = gaussogram_to_grid(c, n, 'window', 'box', 'interp_freq', 'gauss', 'interp', 'nearest');
b = gaussogram_scheme_bands(n, 'window', 'box');
f = 80;
in = find(b.src_lo <= f & f < b.src_hi);
assert(numel(in) == 2);
assert(abs(grid(f + 1, 1) - mean(abs(c(b.out_off(in) + 1)))) < 1e-12, ...
    'box weights should be flat');
fprintf('test_graph_display_fixes passed.\n');
end
