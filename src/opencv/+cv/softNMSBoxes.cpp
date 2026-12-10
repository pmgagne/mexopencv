/**
 * @file softNMSBoxes.cpp
 * @brief mex interface for cv::dnn::softNMSBoxes
 * @ingroup dnn
 */
#include "mexopencv.hpp"
#include "opencv2/dnn.hpp"
using namespace std;
using namespace cv;
using namespace cv::dnn;

namespace {
/// Soft-NMS method map for option processing
const ConstMap<string,int> SoftNMSMethodMap = ConstMap<string,int>
    ("Linear",   1)  // SoftNMSMethod::SOFTNMS_LINEAR
    ("Gaussian", 2); // SoftNMSMethod::SOFTNMS_GAUSSIAN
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
    nargchk(nrhs>=4 && (nrhs%2)==0 && nlhs<=2);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    size_t top_k = 0;
    float sigma = 0.5f;
    SoftNMSMethod method = SoftNMSMethod::SOFTNMS_GAUSSIAN;
    for (int i=4; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "TopK")
            top_k = rhs[i+1].toInt();
        else if (key == "Sigma")
            sigma = rhs[i+1].toFloat();
        else if (key == "Method")
            method = static_cast<SoftNMSMethod>(SoftNMSMethodMap[rhs[i+1].toString()]);
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Process
    vector<Rect> bboxes(rhs[0].toVector<Rect>());
    vector<float> scores(rhs[1].toVector<float>());
    float score_threshold = rhs[2].toFloat();
    float nms_threshold = rhs[3].toFloat();
    vector<int> indices;
    vector<float> updated_scores;
    softNMSBoxes(bboxes, scores, updated_scores, score_threshold,
        nms_threshold, indices, top_k, sigma, method);
    plhs[0] = MxArray(indices);
    if (nlhs > 1)
        plhs[1] = MxArray(updated_scores);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
