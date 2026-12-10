/**
 * @file createMeshBPA.cpp
 * @brief mex interface for cv::createMeshBPA
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nrhs<=3 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    Mat inputCloud(rhs[0].toMat(CV_32F));
    Mat normals(rhs[1].toMat(CV_32F));
    Mat radii;
    if (nrhs > 2)
        radii = rhs[2].toMat(CV_32F);
    Mat vertices, triangles;
    createMeshBPA(inputCloud, normals, vertices, triangles, radii);
    plhs[0] = MxArray(vertices);
    if (nlhs > 1) plhs[1] = MxArray(triangles);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
