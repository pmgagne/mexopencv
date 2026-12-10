/**
 * @file mexopencv_hist.hpp
 * @brief Validation helpers for cv::calcHist / cv::calcBackProject
 *
 * OpenCV validates some of these conditions with CV_Assert, but only after
 * raw pointer arrays (ranges, histSize, channels) have been built. These
 * helpers validate capacities and contents before any raw pointer is passed
 * to OpenCV, so malformed inputs produce controlled MEX errors instead of
 * out-of-bounds reads.
 */
#ifndef MEXOPENCV_HIST_HPP
#define MEXOPENCV_HIST_HPP

#include "mexopencv.hpp"
#include <cmath>
#include <vector>

/** Validate the image set supplied to a histogram operation.
 * @param arrays converted source images (at least one, all 2-D).
 *
 * Requires non-empty images, all of the same size and depth. Channel counts
 * may differ; channels index the concatenated image channels.
 */
inline void validateHistImages(const std::vector<cv::Mat>& arrays)
{
    if (arrays.empty())
        mexErrMsgIdAndTxt("mexopencv:error",
            "At least one image is required");
    const cv::Mat& first = arrays[0];
    if (first.empty())
        mexErrMsgIdAndTxt("mexopencv:error",
            "Images must be non-empty");
    if (first.dims != 2)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Images must be 2-D");
    for (size_t i = 0; i < arrays.size(); ++i) {
        if (arrays[i].empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "Images must be non-empty");
        if (arrays[i].dims != 2)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Images must be 2-D");
        if (arrays[i].size() != first.size())
            mexErrMsgIdAndTxt("mexopencv:error",
                "All images must have the same size");
        if (arrays[i].depth() != first.depth())
            mexErrMsgIdAndTxt("mexopencv:error",
                "All images must have the same depth");
    }
}

/** Validate an optional mask against the first image.
 * @param mask mask matrix (may be empty).
 * @param image first source image.
 */
inline void validateHistMask(const cv::Mat& mask, const cv::Mat& image)
{
    if (!mask.empty() &&
        (mask.size() != image.size() || mask.channels() != 1))
        mexErrMsgIdAndTxt("mexopencv:error",
            "Mask must have the same size as the images and one channel");
}

/** Validate the histogram dimensionality.
 * @param dims number of histogram dimensions.
 * @return dims.
 */
inline int validateHistDims(int dims)
{
    if (dims < 1 || dims > CV_MAX_DIM)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Histogram dimensionality must be between 1 and %d (got %d)",
            CV_MAX_DIM, dims);
    return dims;
}

/** Validate or infer HistSize.
 * @param histSize bin counts per dimension (inferred when empty).
 * @param dims histogram dimensionality.
 * @param ranges bin boundaries per dimension (may be empty for implicit
 *        uniform ranges; inference is then impossible).
 *
 * When histSize is empty it is inferred as numel(ranges{i})-1, matching the
 * public cv.calcHist documentation. Every bin count must be positive.
 */
inline void validateHistSizes(std::vector<int>& histSize, int dims,
    const std::vector<std::vector<float> >& ranges)
{
    if (histSize.empty()) {
        if (static_cast<int>(ranges.size()) != dims)
            mexErrMsgIdAndTxt("mexopencv:error",
                "HistSize is required when ranges are implicit");
        histSize.resize(dims);
        for (int i = 0; i < dims; ++i)
            histSize[i] = static_cast<int>(ranges[i].size()) - 1;
    }
    if (static_cast<int>(histSize.size()) != dims)
        mexErrMsgIdAndTxt("mexopencv:error",
            "HistSize must match histogram dimensionality");
    for (int i = 0; i < dims; ++i)
        if (histSize[i] <= 0)
            mexErrMsgIdAndTxt("mexopencv:error",
                "HistSize must be positive");
}

/** Validate bin boundaries.
 * @param ranges bin boundaries per dimension.
 * @param dims histogram dimensionality.
 * @param histSize bin counts per dimension.
 * @param uniform whether ranges hold exactly two uniform bounds.
 * @param implicitAllowed whether an empty ranges array is legal (uniform
 *        implicit ranges for CV_8U images only).
 *
 * Uniform ranges must have exactly two finite bounds with low < high.
 * Non-uniform ranges must have HistSize(i)+1 finite, strictly increasing
 * bounds. Empty ranges are only accepted when implicitAllowed is true.
 */
inline void validateHistRanges(
    const std::vector<std::vector<float> >& ranges, int dims,
    const std::vector<int>& histSize, bool uniform, bool implicitAllowed)
{
    if (ranges.empty()) {
        if (!implicitAllowed)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Ranges are required for this histogram");
        return;
    }
    if (static_cast<int>(ranges.size()) != dims)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Ranges must match histogram dimensionality");
    for (int i = 0; i < dims; ++i) {
        const std::vector<float>& r = ranges[i];
        if (uniform) {
            if (r.size() != 2)
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Uniform ranges must contain exactly two bounds");
            if (!std::isfinite(r[0]) || !std::isfinite(r[1]))
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Range bounds must be finite");
            if (!(r[0] < r[1]))
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Range bounds must be strictly increasing");
        }
        else {
            if (r.empty())
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Ranges cannot be empty for a non-uniform histogram");
            if (static_cast<int>(r.size()) != histSize[i] + 1)
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Non-uniform ranges must contain HistSize(%d)+1 bounds", i);
            for (size_t k = 0; k < r.size(); ++k)
                if (!std::isfinite(r[k]))
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "Range bounds must be finite");
            for (size_t k = 0; k + 1 < r.size(); ++k)
                if (!(r[k] < r[k+1]))
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "Range bounds must be strictly increasing");
        }
    }
}

/** Validate channel indices.
 * @param channels channel indices (empty means OpenCV's implicit mode).
 * @param dims histogram dimensionality.
 * @param totalChannels total number of channels across all images.
 * @param arrays source images (needed for the implicit mode).
 */
inline void validateHistChannels(const std::vector<int>& channels, int dims,
    int totalChannels, const std::vector<cv::Mat>& arrays)
{
    if (channels.empty()) {
        if (static_cast<int>(arrays.size()) != dims)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Channels are required unless one single-channel image per dimension is supplied");
        for (size_t i = 0; i < arrays.size(); ++i)
            if (arrays[i].channels() != 1)
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Channels are required for multi-channel images");
        return;
    }
    if (static_cast<int>(channels.size()) != dims)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Channels must match histogram dimensionality");
    for (int i = 0; i < dims; ++i)
        if (channels[i] < 0 || channels[i] >= totalChannels)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Channel index %d is out of range", channels[i]);
}

/** Resolve histogram dimensionality from ranges or HistSize.
 * @param ranges bin boundaries per dimension.
 * @param histSize bin counts per dimension.
 * @param uniform whether the histogram is uniform.
 * @return dimensionality.
 */
inline int resolveHistDims(const std::vector<std::vector<float> >& ranges,
    const std::vector<int>& histSize, bool uniform)
{
    if (!ranges.empty())
        return static_cast<int>(ranges.size());
    if (!uniform)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Ranges are required for a non-uniform histogram");
    if (histSize.empty())
        mexErrMsgIdAndTxt("mexopencv:error",
            "HistSize or ranges must be provided");
    return static_cast<int>(histSize.size());
}

/** Build the raw ranges pointer array, preserving the implicit-range case.
 * @param ranges_ptr storage of size dims.
 * @param ranges bin boundaries per dimension.
 * @return pointer array, or NULL when ranges is empty.
 */
inline const float** histRangesArgument(
    std::vector<const float*>& ranges_ptr,
    const std::vector<std::vector<float> >& ranges)
{
    if (ranges.empty())
        return NULL;
    for (size_t i = 0; i < ranges.size(); ++i)
        ranges_ptr[i] = &ranges[i][0];
    return &ranges_ptr[0];
}

#endif // MEXOPENCV_HIST_HPP