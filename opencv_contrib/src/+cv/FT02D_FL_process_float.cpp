/**
 * @file FT02D_FL_process_float.cpp
 * @brief mex interface for cv::ft::FT02D_FL_process_float
 * @ingroup fuzzy
 */
#include "mexopencv.hpp"
#include "opencv2/fuzzy.hpp"
using namespace std;
using namespace cv;

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat matrix(rhs[0].toMat(CV_32F)), output;
    int radius = rhs[1].toInt();
    cv::ft::FT02D_FL_process_float(matrix, radius, output);
    plhs[0] = MxArray(output);
}
