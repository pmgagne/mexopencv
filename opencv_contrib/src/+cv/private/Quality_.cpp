/**
 * @file Quality_.cpp
 * @brief mex interface for the cv::quality::QualityBase family
 * @ingroup quality
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/quality.hpp"
using namespace std;
using namespace cv;
using namespace cv::quality;

// Persistent objects
namespace {
MxObjectRegistry<QualityBase> obj_;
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
    nargchk(nrhs>=2 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // Constructor is called. Create a new object from argument
    if (method == "new") {
        nargchk(nrhs>=4 && nlhs<=1);
        string type(rhs[2].toString());
        Ptr<QualityBase> obj;
        if (type == "MSE")
            obj = QualityMSE::create(rhs[3].toMat());
        else if (type == "PSNR") {
            double maxPixelValue = (nrhs > 4) ?
                rhs[4].toDouble() : QualityPSNR::MAX_PIXEL_VALUE_DEFAULT;
            obj = QualityPSNR::create(rhs[3].toMat(), maxPixelValue);
        }
        else if (type == "SSIM")
            obj = QualitySSIM::create(rhs[3].toMat());
        else if (type == "GMSD")
            obj = QualityGMSD::create(rhs[3].toMat());
        else if (type == "BRISQUE") {
            nargchk(nrhs==5);
            string model(rhs[3].toString()), range(rhs[4].toString());
            obj = QualityBRISQUE::create(model, range);
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized quality metric %s", type.c_str());
        int new_id = obj_.add(obj, "Quality");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<QualityBase> obj = obj_.get(id, "Quality");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Quality");
    }
    else if (method == "compute") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat img(rhs[2].toMat());
        plhs[0] = MxArray(obj->compute(img));
    }
    else if (method == "getQualityMap") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat dst;
        obj->getQualityMap(dst);
        plhs[0] = MxArray(dst);
    }
    else if (method == "clear") {
        nargchk(nrhs==2 && nlhs==0);
        obj->clear();
    }
    else if (method == "empty") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->empty());
    }
    else if (method == "setMaxPixelValue") {
        nargchk(nrhs==3 && nlhs==0);
        Ptr<QualityPSNR> p = dynamic_pointer_cast<QualityPSNR>(obj);
        if (p.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "setMaxPixelValue is only supported for PSNR quality metric");
        p->setMaxPixelValue(rhs[2].toDouble());
    }
    else if (method == "getMaxPixelValue") {
        nargchk(nrhs==2 && nlhs==1);
        Ptr<QualityPSNR> p = dynamic_pointer_cast<QualityPSNR>(obj);
        if (p.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "getMaxPixelValue is only supported for PSNR quality metric");
        plhs[0] = MxArray(p->getMaxPixelValue());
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
