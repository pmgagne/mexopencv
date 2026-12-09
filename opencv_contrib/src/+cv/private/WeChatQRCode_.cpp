/**
 * @file WeChatQRCode_.cpp
 * @brief mex interface for cv::wechat_qrcode::WeChatQRCode
 * @ingroup wechat_qrcode
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/wechat_qrcode.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
MxObjectRegistry<wechat_qrcode::WeChatQRCode> obj_;
}

/**
 * Main entry called from Matlab
 * @param nlhs number of left-hand-side arguments
 * @param plhs pointers to mxArrays in the left-hand-side
 * @param nrhs number of right-hand-side arguments
 * @param prhs pointers to mxArrays in the right-hand-side
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    // Check the number of arguments
    nargchk(nrhs>=2 && nlhs<=2);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // Constructor is called. Create a new object from argument
    if (method == "new") {
        nargchk(nrhs<=4 && nlhs<=1);
        string detector_model_path = (nrhs > 2) ? rhs[2].toString() : string();
        string super_resolution_model_path = (nrhs > 3) ? rhs[3].toString() : string();
        int new_id = obj_.add(makePtr<wechat_qrcode::WeChatQRCode>(
            detector_model_path, super_resolution_model_path), "wechat_qrcode::WeChatQRCode");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<wechat_qrcode::WeChatQRCode> obj = obj_.get(id, "wechat_qrcode::WeChatQRCode");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "wechat_qrcode::WeChatQRCode");
    }
    else if (method == "detectAndDecode") {
        nargchk(nrhs==3 && nlhs<=2);
        Mat img(rhs[2].toMat());
        vector<Mat> points;
        vector<string> results(obj->detectAndDecode(img, points));
        plhs[0] = MxArray(results);
        if (nlhs > 1)
            plhs[1] = MxArray(points);
    }
    else if (method == "setScaleFactor") {
        nargchk(nrhs==3 && nlhs==0);
        obj->setScaleFactor(rhs[2].toFloat());
    }
    else if (method == "getScaleFactor") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->getScaleFactor());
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
