/**
 * @file orientNormalsConsistent.cpp
 * @brief mex interface for cv::orientNormalsConsistent
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int k = 30;
    for (int i=2; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "K")
            k = rhs[i+1].toInt();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    Mat inputCloud(rhs[0].toMat(CV_32F));
    Mat normals(rhs[1].toMat(CV_32F));
    orientNormalsConsistent(inputCloud, normals, k);
    plhs[0] = MxArray(normals);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
