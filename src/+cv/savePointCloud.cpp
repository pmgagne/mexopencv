/**
 * @file savePointCloud.cpp
 * @brief mex interface for cv::savePointCloud
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nrhs<=4 && nlhs==0);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string filename(rhs[0].toString());
    // the point-cloud encoders expect an Nx1 CV_32FC3 layout; accept Nx3 too
    Mat vertices(rhs[1].toMat(CV_32F));
    if (vertices.channels() == 1 && vertices.cols == 3)
        vertices = vertices.reshape(3, 0);
    Mat normals, rgb;
    if (nrhs > 2) {
        normals = rhs[2].toMat(CV_32F);
        if (normals.channels() == 1 && normals.cols == 3)
            normals = normals.reshape(3, 0);
    }
    if (nrhs > 3) {
        rgb = rhs[3].toMat(CV_32F);
        if (rgb.channels() == 1 && rgb.cols == 3)
            rgb = rgb.reshape(3, 0);
    }
    savePointCloud(filename, vertices, normals, rgb);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
