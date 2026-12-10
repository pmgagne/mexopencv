/**
 * @file RgbdNormals_.cpp
 * @brief mex interface for cv::RgbdNormals
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
MxObjectRegistry<RgbdNormals> obj_;
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=1);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs<=9 && nlhs<=1);
        int rows = (nrhs > 2) ? rhs[2].toInt() : 0;
        int cols = (nrhs > 3) ? rhs[3].toInt() : 0;
        int depth = (nrhs > 4) ? rhs[4].toInt() : 0;
        Mat K;
        if (nrhs > 5 && !rhs[5].isEmpty()) K = rhs[5].toMat();
        int window_size = (nrhs > 6) ? rhs[6].toInt() : 5;
        float diff_threshold = (nrhs > 7) ? rhs[7].toFloat() : 50.f;
        int m = (nrhs > 8) ? rhs[8].toInt() : 0;
        int new_id = obj_.add(RgbdNormals::create(rows, cols, depth, K,
            window_size, diff_threshold,
            static_cast<RgbdNormals::RgbdNormalsMethod>(m)), "RgbdNormals");
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<RgbdNormals> obj = obj_.get(id, "RgbdNormals");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "RgbdNormals");
    }
    else if (method == "apply") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat points(rhs[2].toMat(CV_32F)), normals;
        obj->apply(points, normals);
        plhs[0] = MxArray(normals);
    }
    else if (method == "cache") {
        nargchk(nrhs==2 && nlhs==0);
        obj->cache();
    }
    else if (method == "getRows") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<double>(obj->getRows())); }
    else if (method == "setRows") { nargchk(nrhs==3 && nlhs==0); obj->setRows(rhs[2].toInt()); }
    else if (method == "getCols") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<double>(obj->getCols())); }
    else if (method == "setCols") { nargchk(nrhs==3 && nlhs==0); obj->setCols(rhs[2].toInt()); }
    else if (method == "getWindowSize") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<double>(obj->getWindowSize())); }
    else if (method == "setWindowSize") { nargchk(nrhs==3 && nlhs==0); obj->setWindowSize(rhs[2].toInt()); }
    else if (method == "getDepth") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<double>(obj->getDepth())); }
    else if (method == "getK") { nargchk(nrhs==2 && nlhs<=1); Mat v; obj->getK(v); plhs[0] = MxArray(v); }
    else if (method == "setK") { nargchk(nrhs==3 && nlhs==0); Mat v(rhs[2].toMat()); obj->setK(v); }
    else if (method == "getMethod") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<int>(obj->getMethod())); }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
