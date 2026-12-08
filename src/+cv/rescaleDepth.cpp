/**
 * @file rescaleDepth.cpp
 * @brief mex interface for cv::rescaleDepth
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nrhs<=3 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat in(rhs[0].toMat());
    int type = ClassNameMap[rhs[1].toString()];
    double depth_factor = (nrhs > 2) ? rhs[2].toDouble() : 1000.0;
    Mat out;
    rescaleDepth(in, type, out, depth_factor);
    plhs[0] = MxArray(out);
}
