/**
 * @file NMSBoxesBatched.cpp
 * @brief mex interface for cv::dnn::NMSBoxesBatched
 * @ingroup dnn
 */
#include "mexopencv.hpp"
#include "opencv2/dnn.hpp"
using namespace std;
using namespace cv;
using namespace cv::dnn;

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
    nargchk(nrhs>=5 && (nrhs%2)==1 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    float eta = 1.0f;
    int top_k = 0;
    for (int i=5; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Eta")
            eta = rhs[i+1].toFloat();
        else if (key == "TopK")
            top_k = rhs[i+1].toInt();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Process
    vector<Rect> bboxes(rhs[0].toVector<Rect>());
    vector<float> scores(rhs[1].toVector<float>());
    vector<int> class_ids(rhs[2].toVector<int>());
    float score_threshold = rhs[3].toFloat();
    float nms_threshold = rhs[4].toFloat();
    vector<int> indices;
    NMSBoxesBatched(bboxes, scores, class_ids, score_threshold, nms_threshold,
        indices, eta, top_k);
    plhs[0] = MxArray(indices);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
