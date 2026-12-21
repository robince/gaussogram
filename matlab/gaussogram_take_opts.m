function [vals, rest] = gaussogram_take_opts(defaults, varargin)
%GAUSSOGRAM_TAKE_OPTS  Split function-specific name-value options from the shared ones.
%   [vals, rest] = GAUSSOGRAM_TAKE_OPTS(defaults, name, value, ...)
%   defaults is a struct of option names and default values. Matching pairs
%   (case-insensitive) go to vals; the others are returned in order in rest,
%   for GAUSSOGRAM_PARSE_OPTS.
vals = defaults;
names = fieldnames(defaults);
rest = {};
if mod(numel(varargin), 2) ~= 0
    error('gaussogram:options', 'Options must be name-value pairs.');
end
for k = 1:2:numel(varargin)
    name = varargin{k};
    hit = [];
    if ischar(name) || isstring(name)
        hit = find(strcmpi(name, names));
    end
    if isempty(hit)
        rest = [rest, varargin(k:k + 1)]; %#ok<AGROW>
    else
        vals.(names{hit}) = varargin{k + 1};
    end
end
end
