/**
 * @file Rapid_.cpp
 * @brief mex interface for the cv::rapid::Tracker family
 * @ingroup rapid
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/rapid.hpp"
using namespace std;
using namespace cv;
using namespace cv::rapid;

// Persistent objects
namespace {
MxObjectRegistry<rapid::Tracker> obj_;
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=3);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs>=5 && nlhs<=1);
        string type(rhs[2].toString());
        Mat pts3d(rhs[3].toMat(CV_32F));
        if (pts3d.channels() == 1 && pts3d.cols == 3)
            pts3d = pts3d.reshape(3, 0);
        Mat tris(rhs[4].toMat(CV_32S));
        if (tris.channels() == 1 && tris.cols == 3)
            tris = tris.reshape(3, 0);
        int new_id = 0;
        if (type == "Rapid")
            new_id = obj_.add(Rapid::create(pts3d, tris), "Rapid");
        else if (type == "OLS") {
            int histBins = (nrhs > 5) ? rhs[5].toInt() : 8;
            int sobel = (nrhs > 6) ? rhs[6].toInt() : 10;
            new_id = obj_.add(OLSTracker::create(pts3d, tris, histBins,
                static_cast<uchar>(sobel)), "Rapid");
        }
        else if (type == "GOS") {
            int histBins = (nrhs > 5) ? rhs[5].toInt() : 4;
            int sobel = (nrhs > 6) ? rhs[6].toInt() : 10;
            new_id = obj_.add(GOSTracker::create(pts3d, tris, histBins,
                static_cast<uchar>(sobel)), "Rapid");
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized tracker type %s", type.c_str());
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<rapid::Tracker> obj = obj_.get(id, "Rapid");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Rapid");
    }
    else if (method == "compute") {
        nargchk(nrhs>=8 && nrhs<=9 && nlhs<=3);
        Mat img(rhs[2].toMat());
        int num = rhs[3].toInt();
        int len = rhs[4].toInt();
        Mat K(rhs[5].toMat(CV_64F));
        Mat rvec(rhs[6].toMat(CV_64F)), tvec(rhs[7].toMat(CV_64F));
        TermCriteria tc(TermCriteria::MAX_ITER | TermCriteria::EPS, 5, 1.5);
        if (nrhs > 8) tc = rhs[8].toTermCriteria();
        float score = obj->compute(img, num, len, K, rvec, tvec, tc);
        plhs[0] = MxArray(score);
        if (nlhs > 1) plhs[1] = MxArray(rvec);
        if (nlhs > 2) plhs[2] = MxArray(tvec);
    }
    else if (method == "clearState") {
        nargchk(nrhs==2 && nlhs==0);
        obj->clearState();
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
