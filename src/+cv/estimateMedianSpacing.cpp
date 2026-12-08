/**
 * @file estimateMedianSpacing.cpp
 * @brief mex interface for cv::estimateMedianSpacing
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat inputCloud(rhs[0].toMat(CV_32F));
    plhs[0] = MxArray(estimateMedianSpacing(inputCloud));
}
