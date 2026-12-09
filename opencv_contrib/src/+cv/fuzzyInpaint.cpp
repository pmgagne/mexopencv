/**
 * @file fuzzyInpaint.cpp
 * @brief mex interface for cv::ft::inpaint
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

namespace {
const ConstMap<string,int> FunctionMap = ConstMap<string,int>
    ("Linear", cv::ft::LINEAR)
    ("Sinus",  cv::ft::SINUS);
const ConstMap<string,int> AlgorithmMap = ConstMap<string,int>
    ("OneStep",   cv::ft::ONE_STEP)
    ("MultiStep", cv::ft::MULTI_STEP)
    ("Iterative", cv::ft::ITERATIVE);
}

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==5 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat image(rhs[0].toMat(CV_8U)), mask(rhs[1].toMat(CV_8U)), output;
    int radius = rhs[2].toInt();
    int function = FunctionMap[rhs[3].toString()];
    int algorithm = AlgorithmMap[rhs[4].toString()];
    cv::ft::inpaint(image, mask, output, radius, function, algorithm);
    plhs[0] = MxArray(output);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
