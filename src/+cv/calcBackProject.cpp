/**
 * @file calcBackProject.cpp
 * @brief mex interface for cv::calcBackProject
 * @ingroup imgproc
 * @author Kota Yamaguchi
 * @date 2011
 */
#include "mexopencv.hpp"
#include "mexopencv_hist.hpp"
#include "opencv2/imgproc.hpp"
using namespace std;
using namespace cv;

namespace {
/// determine histogram dimensionality: 1-D, 2-D, or N-D
int histogram_dims(const SparseMat &hist)
{
    return ((hist.dims() > 2) ? hist.dims() :
        ((hist.size(0) == 1 || hist.size(1) == 1) ? 1 : 2));
}

/// determine histogram dimensionality: 1-D, 2-D, or N-D
int histogram_dims(const MatND &hist)
{
    return ((hist.dims > 2) ? hist.dims :
        ((hist.rows == 1 || hist.cols == 1) ? 1 : 2));
}

/// bin counts per dimension, collapsing a 1-D row/column vector
vector<int> histSizes(const SparseMat& hist)
{
    const int dims = histogram_dims(hist);
    vector<int> sizes(dims);
    if (dims == 1)
        sizes[0] = static_cast<int>(hist.size(0) * hist.size(1));
    else
        for (int i = 0; i < dims; ++i)
            sizes[i] = static_cast<int>(hist.size(i));
    return sizes;
}

/// bin counts per dimension, collapsing a 1-D row/column vector
vector<int> histSizes(const MatND& hist)
{
    const int dims = histogram_dims(hist);
    vector<int> sizes(dims);
    if (dims == 1)
        sizes[0] = hist.rows * hist.cols;
    else
        for (int i = 0; i < dims; ++i)
            sizes[i] = hist.size[i];
    return sizes;
}
}

/**
 * Main entry called from Matlab
 * @param nlhs number of left-hand-side arguments
 * @param plhs pointers to mxArrays in the left-hand-side
 * @param nrhs number of right-hand-side arguments
 * @param prhs pointers to mxArrays in the right-hand-side
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    // Check the number of arguments
    nargchk(nrhs>=3 && (nrhs%2)==1 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // source arrays (cell array of images)
    vector<Mat> arrays;
    {
        vector<MxArray> arrays_(rhs[0].toVector<MxArray>());
        arrays.reserve(arrays_.size());
        for (vector<MxArray>::const_iterator it = arrays_.begin(); it != arrays_.end(); ++it)
            arrays.push_back(it->toMat(it->isUint8() ? CV_8U :
                (it->isUint16() ? CV_16U : CV_32F)));
    }
    validateHistImages(arrays);

    // channels: default to use all channels from all images
    int total_channels = 0;
    for (vector<Mat>::const_iterator it = arrays.begin(); it != arrays.end(); ++it)
        total_channels += it->channels();
    vector<int> channels(total_channels);
    for (int i=0; i<total_channels; ++i)
        channels[i] = i;

    // ranges (cell array of vectors): bin boundaries in each hist dimension
    vector<vector<float> > ranges(MxArrayToVectorVectorPrimitive<float>(rhs[2]));

    // Option processing
    double scale = 1.0;
    bool uniform = false;
    for (int i=3; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Channels")
            channels = rhs[i+1].toVector<int>();
        else if (key == "Scale")
            scale = rhs[i+1].toDouble();
        else if (key == "Uniform")
            uniform = rhs[i+1].toBool();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Histogram and its shape
    SparseMat shist;
    MatND dhist;
    const bool isSparse = rhs[1].isSparse();
    int hist_dims = 0;
    vector<int> histSize;
    if (isSparse) {
        shist = rhs[1].toSparseMat(CV_32F);
        if (shist.dims() < 1 || shist.size(0) <= 0 || shist.size(1) <= 0)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Histogram must be non-empty");
        histSize = histSizes(shist);
    }
    else {
        dhist = rhs[1].toMatND(CV_32F);
        if (dhist.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "Histogram must be non-empty");
        histSize = histSizes(dhist);
    }
    hist_dims = static_cast<int>(histSize.size());
    validateHistDims(hist_dims);
    for (int i = 0; i < hist_dims; ++i)
        if (histSize[i] <= 0)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Histogram dimensions must be positive");

    // Validate ranges/channels before any raw pointer is passed to OpenCV.
    const bool implicitRanges = ranges.empty();
    if (implicitRanges && (!uniform || arrays[0].depth() != CV_8U))
        mexErrMsgIdAndTxt("mexopencv:error",
            "Implicit ranges are only supported for uniform uint8 histograms");
    validateHistRanges(ranges, hist_dims, histSize, uniform, implicitRanges);
    validateHistChannels(channels, hist_dims, total_channels, arrays);

    vector<const float*> ranges_ptr(hist_dims);
    const float** ranges_arg = histRangesArgument(ranges_ptr, ranges);

    // Process
    Mat backProject;
    if (isSparse) {
        calcBackProject((arrays.empty() ? NULL : &arrays[0]), arrays.size(),
            (channels.empty() ? NULL : &channels[0]), shist, backProject,
            ranges_arg, scale, uniform);
    }
    else {
        calcBackProject((arrays.empty() ? NULL : &arrays[0]), arrays.size(),
            (channels.empty() ? NULL : &channels[0]), dhist, backProject,
            ranges_arg, scale, uniform);
    }
    plhs[0] = MxArray(backProject);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}