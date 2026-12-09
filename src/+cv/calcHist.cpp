/**
 * @file calcHist.cpp
 * @brief mex interface for cv::calcHist
 * @ingroup imgproc
 * @author Kota Yamaguchi
 * @date 2011
 */
#include "mexopencv.hpp"
#include "mexopencv_hist.hpp"
#include "opencv2/imgproc.hpp"
using namespace std;
using namespace cv;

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
    nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=1);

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

    // channels: default to use all channels from all images to compute hist
    int total_channels = 0;
    for (vector<Mat>::const_iterator it = arrays.begin(); it != arrays.end(); ++it)
        total_channels += it->channels();
    vector<int> channels(total_channels);
    for (int i=0; i<total_channels; ++i)
        channels[i] = i;

    // ranges (cell array of vectors): bin boundaries in each hist dimension
    vector<vector<float> > ranges(MxArrayToVectorVectorPrimitive<float>(rhs[1]));
    int dims = static_cast<int>(ranges.size());  // histogram dimensionality

    // histSize: number of levels in each hist dimension (non-uniform case)
    vector<int> histSize(dims);
    for (mwIndex i=0; i<dims; ++i)
        histSize[i] = (!ranges[i].empty() ? ranges[i].size() - 1 : 0);

    // Option processing
    Mat mask;
    bool uniform = false;
    MxArray hist0(static_cast<mxArray*>(NULL));
    bool accumulate = false;
    bool sparse = false;
    for (int i=2; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Channels")
            channels = rhs[i+1].toVector<int>();
        else if (key == "Mask")
            mask = rhs[i+1].toMat(CV_8U);
        else if (key == "HistSize")
            histSize = rhs[i+1].toVector<int>();
        else if (key == "Uniform")
            uniform = rhs[i+1].toBool();
        else if (key == "Hist") {
            hist0 = rhs[i+1];  // either MatND or SparseMat
            accumulate = true;
        }
        else if (key == "Sparse")
            sparse = rhs[i+1].toBool();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Validate capacities and contents before building raw pointer arrays.
    dims = resolveHistDims(ranges, histSize, uniform);
    validateHistDims(dims);
    validateHistSizes(histSize, dims, ranges);
    const bool implicitRanges = ranges.empty();
    if (implicitRanges && arrays[0].depth() != CV_8U)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Implicit uniform ranges are only supported for uint8 images");
    validateHistRanges(ranges, dims, histSize, uniform, implicitRanges);
    validateHistChannels(channels, dims, total_channels, arrays);
    validateHistMask(mask, arrays[0]);

    vector<const float*> ranges_ptr(dims);
    const float** ranges_arg = histRangesArgument(ranges_ptr, ranges);

    // Process
    if (sparse) {
        SparseMat hist;
        if (accumulate) hist = hist0.toSparseMat(CV_32F);
        calcHist((!arrays.empty() ? &arrays[0] : NULL), arrays.size(),
            (!channels.empty() ? &channels[0] : NULL), mask, hist, dims,
            (!histSize.empty() ? &histSize[0] : NULL),
            ranges_arg, uniform, accumulate);
        plhs[0] = MxArray(hist);  // 2D sparse matrix
    }
    else {
        MatND hist;
        if (accumulate) hist = hist0.toMatND(CV_32F);
        calcHist((!arrays.empty() ? &arrays[0] : NULL), arrays.size(),
            (!channels.empty() ? &channels[0] : NULL), mask, hist, dims,
            (!histSize.empty() ? &histSize[0] : NULL),
            ranges_arg, uniform, accumulate);
        plhs[0] = MxArray(hist);  // multi-dim dense array
    }
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}