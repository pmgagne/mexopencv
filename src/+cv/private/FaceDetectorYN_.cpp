/**
 * @file FaceDetectorYN_.cpp
 * @brief mex interface for cv::FaceDetectorYN
 * @ingroup objdetect
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/objdetect/face.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
MxObjectRegistry<FaceDetectorYN> obj_;
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=2);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs>=5 && nrhs<=10 && nlhs<=1);
        string model(rhs[2].toString());
        string config = (nrhs > 3 && !rhs[3].isEmpty()) ? rhs[3].toString() : string();
        Size input_size(rhs[4].toSize());
        float st = (nrhs > 5) ? rhs[5].toFloat() : 0.9f;
        float nt = (nrhs > 6) ? rhs[6].toFloat() : 0.3f;
        int tk = (nrhs > 7) ? rhs[7].toInt() : 5000;
        int bi = (nrhs > 8) ? rhs[8].toInt() : 0;
        int ti = (nrhs > 9) ? rhs[9].toInt() : 0;
        int new_id = obj_.add(FaceDetectorYN::create(model, config, input_size,
            st, nt, tk, bi, ti), "FaceDetectorYN");
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<FaceDetectorYN> obj = obj_.get(id, "FaceDetectorYN");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "FaceDetectorYN");
    }
    else if (method == "detect") {
        nargchk(nrhs==3 && nlhs<=2);
        Mat image(rhs[2].toMat());
        Mat faces;
        obj->detect(image, faces);
        int n = faces.empty() ? 0 : faces.rows;
        plhs[0] = MxArray(faces);
        if (nlhs > 1) plhs[1] = MxArray(n);
    }
    else if (method == "setInputSize") { nargchk(nrhs==3 && nlhs==0); obj->setInputSize(rhs[2].toSize()); }
    else if (method == "getInputSize") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->getInputSize()); }
    else if (method == "setScoreThreshold") { nargchk(nrhs==3 && nlhs==0); obj->setScoreThreshold(rhs[2].toFloat()); }
    else if (method == "getScoreThreshold") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->getScoreThreshold()); }
    else if (method == "setNMSThreshold") { nargchk(nrhs==3 && nlhs==0); obj->setNMSThreshold(rhs[2].toFloat()); }
    else if (method == "getNMSThreshold") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->getNMSThreshold()); }
    else if (method == "setTopK") { nargchk(nrhs==3 && nlhs==0); obj->setTopK(rhs[2].toInt()); }
    else if (method == "getTopK") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->getTopK()); }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
