/**
 * @file removeRadiusOutliers.cpp
 * @brief mex interface for cv::removeRadiusOutliers
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    double radius = rhs[1].toDouble();
    int minNeighbors = 16;
    for (int i=2; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "MinNeighbors")
            minNeighbors = rhs[i+1].toInt();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    Mat inputCloud(rhs[0].toMat(CV_32F)), outputCloud, keptIndices;
    removeRadiusOutliers(inputCloud, outputCloud, radius, minNeighbors, keptIndices);
    plhs[0] = MxArray(outputCloud);
    if (nlhs > 1) plhs[1] = MxArray(keptIndices);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
