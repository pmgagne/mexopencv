/**
 * @file loadPointCloud.cpp
 * @brief mex interface for cv::loadPointCloud
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=3);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string filename(rhs[0].toString());
    Mat vertices, normals, rgb;
    loadPointCloud(filename, vertices, normals, rgb);
    plhs[0] = MxArray(vertices);
    if (nlhs > 1) plhs[1] = MxArray(normals);
    if (nlhs > 2) plhs[2] = MxArray(rgb);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
