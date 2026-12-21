function [bands, screens, total] = gaussogram_band_screens(n, opts)
%GAUSSOGRAM_BAND_SCREENS  Band layout and each band's frequency window.
%   opts is the struct from GAUSSOGRAM_PARSE_OPTS. The windows are read off the
%   transform of an impulse, so they follow every option exactly.
args = {'scheme', opts.scheme, 'window', opts.window, ...
    'top_window', opts.top_window, 'bands_per_octave', opts.bands_per_octave};
bands = gaussogram_scheme_bands(n, args{:});
delta = zeros(n, 1);
delta(1) = 1;
c = gaussogram(delta, args{:});
total = numel(c);
screens = cell(numel(bands.width), 1);
for b = 1:numel(bands.width)
    screens{b} = real(fft(c(bands.out_off(b) + (1:bands.width(b)))));
end
end
