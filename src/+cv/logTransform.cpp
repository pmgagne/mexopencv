/**
 * @file logTransform.cpp
 * @brief mex interface for cv::intensity_transform::logTransform
 * @ingroup intensity_transform
 */
#include "mexopencv.hpp"
#include "opencv2/intensity_transform.hpp"
using namespace std;
using namespace cv;

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat input(rhs[0].toMat()), output;
    intensity_transform::logTransform(input, output);
    plhs[0] = MxArray(output);
}
