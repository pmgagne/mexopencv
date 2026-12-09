/**
 * @file omnidirProjectPoints.cpp
 * @brief mex interface for cv::omnidir::projectPoints
 * @ingroup ccalib
 */
#include "mexopencv.hpp"
#include "opencv2/ccalib/omnidir.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==6 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat objectPoints(rhs[0].toMat(CV_64F));
    if (objectPoints.channels() == 1 && objectPoints.cols == 3)
        objectPoints = objectPoints.reshape(3, 0);  // CV_64FC3
    Mat rvec(rhs[1].toMat(CV_64F)), tvec(rhs[2].toMat(CV_64F));
    Mat K(rhs[3].toMat(CV_64F));
    double xi = rhs[4].toDouble();
    Mat D(rhs[5].toMat(CV_64F)), imagePoints, jacobian;
    omnidir::projectPoints(objectPoints, imagePoints, rvec, tvec, K, xi, D, jacobian);
    plhs[0] = MxArray(imagePoints);
    if (nlhs > 1) plhs[1] = MxArray(jacobian);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
