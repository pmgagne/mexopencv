/**
 * @file loadGaussianSplats.cpp
 * @brief mex interface for cv::loadGaussianSplats
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=1 && nrhs<=2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string filename(rhs[0].toString());
    vector<string> ply_properties;
    if (nrhs > 1)
        ply_properties = rhs[1].toVector<string>();
    Mat splats;
    loadGaussianSplats(filename, splats, ply_properties);
    plhs[0] = MxArray(splats);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
