function fs = gaussogram_check_fs(fs)
%GAUSSOGRAM_CHECK_FS  Validate a sampling rate (positive finite scalar).
if ~(isnumeric(fs) && isscalar(fs) && isreal(fs) && isfinite(fs) && fs > 0)
    error('gaussogram:fs', 'fs must be a positive scalar.');
end
fs = double(fs);
end
