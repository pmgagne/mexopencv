/**
 * @file removeStatisticalOutliers.cpp
 * @brief mex interface for cv::removeStatisticalOutliers
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=1 && (nrhs%2)==1 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int meanK = 20;
    double stddevMulThresh = 2.0;
    for (int i=1; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "MeanK")
            meanK = rhs[i+1].toInt();
        else if (key == "StddevMulThresh")
            stddevMulThresh = rhs[i+1].toDouble();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    Mat inputCloud(rhs[0].toMat(CV_32F)), outputCloud, keptIndices;
    removeStatisticalOutliers(inputCloud, outputCloud, meanK, stddevMulThresh, keptIndices);
    plhs[0] = MxArray(outputCloud);
    if (nlhs > 1) plhs[1] = MxArray(keptIndices);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
