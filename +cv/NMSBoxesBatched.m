%NMSBOXESBATCHED  Performs batched non maximum suppression across classes
%
%    indices = cv.NMSBoxesBatched(bboxes, scores, class_ids, score_threshold, nms_threshold)
%    indices = cv.NMSBoxesBatched(..., 'OptionName', optionValue, ...)
%
% ## Input
% * __bboxes__ set of bounding boxes to apply NMS. An Nx4 matrix or a cell
%   array of `[x,y,w,h]` rectangles.
% * __scores__ set of corresponding confidences.
% * __class_ids__ set of corresponding class ids (integers).
% * __score_threshold__ threshold used to filter boxes by score.
% * __nms_threshold__ threshold used in non maximum suppression.
%
% ## Output
% * __indices__ the kept indices of `bboxes` after NMS (0-based).
%
% ## Options
% * __Eta__ coefficient in adaptive threshold formula:
%   `nms_threshold(i+1) = Eta * nms_threshold(i)`. default 1.0
% * __TopK__ if `>0`, keep at most `TopK` picked indices. default 0
%
% See also: cv.Net.NMSBoxes, cv.softNMSBoxes
%
