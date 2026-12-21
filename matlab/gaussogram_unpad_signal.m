function x = gaussogram_unpad_signal(y, p)
%GAUSSOGRAM_UNPAD_SIGNAL  Undo GAUSSOGRAM_PAD_SIGNAL on a length-n signal.
%   x = GAUSSOGRAM_UNPAD_SIGNAL(y, p) cuts the original samples out of y (n
%   rows, for example the output of GAUSSOGRAM_INVERSE_REAL) and adds back the
%   trend that padding removed. p is the struct from GAUSSOGRAM_PAD_SIGNAL.
if size(y, 1) ~= p.n
    error('gaussogram:signal', 'y must have %d rows.', p.n);
end
x = y(p.start + (1:p.length), :) + p.trend;
end
