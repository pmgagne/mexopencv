%SOFTNMSBOXES  Performs soft non maximum suppression
%
%    indices = cv.softNMSBoxes(bboxes, scores, score_threshold, nms_threshold)
%    [indices, updated_scores] = cv.softNMSBoxes(...)
%    [...] = cv.softNMSBoxes(..., 'OptionName', optionValue, ...)
%
% Reference: https://arxiv.org/abs/1704.04503
%
% ## Input
% * __bboxes__ set of bounding boxes to apply Soft-NMS. An Nx4 matrix or a
%   cell array of `[x,y,w,h]` rectangles.
% * __scores__ set of corresponding confidences.
% * __score_threshold__ threshold used to filter boxes by score.
% * __nms_threshold__ threshold used in non maximum suppression.
%
% ## Output
% * __indices__ the kept indices of `bboxes` after Soft-NMS (0-based).
% * __updated_scores__ set of corresponding updated confidences.
%
% ## Options
% * __TopK__ keep at most `TopK` picked indices. default 0
% * __Sigma__ parameter of Gaussian weighting. default 0.5
% * __Method__ Gaussian or linear weighting. One of `'Gaussian'` (default)
%   or `'Linear'`.
%
% See also: cv.NMSBoxesBatched, cv.Net.NMSBoxes
%
