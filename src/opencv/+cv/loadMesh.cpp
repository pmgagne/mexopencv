/**
 * @file loadMesh.cpp
 * @brief mex interface for cv::loadMesh
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==1 && nlhs<=5);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string filename(rhs[0].toString());
    Mat vertices, normals, colors, texCoords;
    vector<Mat> indices;
    loadMesh(filename, vertices, indices, normals, colors, texCoords);
    plhs[0] = MxArray(vertices);
    if (nlhs > 1) plhs[1] = MxArray(indices);
    if (nlhs > 2) plhs[2] = MxArray(normals);
    if (nlhs > 3) plhs[3] = MxArray(colors);
    if (nlhs > 4) plhs[4] = MxArray(texCoords);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
