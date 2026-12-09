/**
 * @file orientNormals.cpp
 * @brief mex interface for cv::orientNormals
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==3 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat inputCloud(rhs[0].toMat(CV_32F));
    Mat normals(rhs[1].toMat(CV_32F));
    Point3f viewpoint(rhs[2].toPoint3f());
    orientNormals(inputCloud, normals, viewpoint);
    plhs[0] = MxArray(normals);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
