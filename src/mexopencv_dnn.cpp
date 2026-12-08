/**
 * @file mexopencv_dnn.cpp
 * @brief Common definitions for the dnn module
 * @ingroup dnn
 */
#include "mexopencv_dnn.hpp"
#include <opencv2/dnn.hpp>

using namespace std;
using namespace cv;
using namespace cv::dnn;

namespace {
/// Computation backends for option processing
const ConstMap<string,int> BackendsMap = ConstMap<string,int>
    ("Default",         DNN_BACKEND_DEFAULT)
    ("InferenceEngine", DNN_BACKEND_INFERENCE_ENGINE)
    ("OpenCV",          DNN_BACKEND_OPENCV)
    ("VKCOM",           DNN_BACKEND_VKCOM)
    ("CUDA",            DNN_BACKEND_CUDA)
    ("WebNN",           DNN_BACKEND_WEBNN)
    ("TIMVX",           DNN_BACKEND_TIMVX)
    ("CANN",            DNN_BACKEND_CANN);

/// Computation target devices for option processing
const ConstMap<string,int> TargetsMap = ConstMap<string,int>
    ("CPU",        DNN_TARGET_CPU)
    ("OpenCL",     DNN_TARGET_OPENCL)
    ("OpenCL_FP16",DNN_TARGET_OPENCL_FP16)
    ("Myriad",     DNN_TARGET_MYRIAD)
    ("Vulkan",     DNN_TARGET_VULKAN)
    ("FPGA",       DNN_TARGET_FPGA)
    ("CUDA",       DNN_TARGET_CUDA)
    ("CUDA_FP16",  DNN_TARGET_CUDA_FP16)
    ("HDDL",       DNN_TARGET_HDDL)
    ("NPU",        DNN_TARGET_NPU)
    ("CPU_FP16",   DNN_TARGET_CPU_FP16);
}

namespace mexopencv {
namespace dnn {

int toBackend(const string& name)
{
    return BackendsMap[name];
}

int toTarget(const string& name)
{
    return TargetsMap[name];
}

bool modelMethod(Model& obj, const string& method,
    int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[])
{
    vector<MxArray> rhs(prhs, prhs+nrhs);

    if (method == "setInputSize") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setInputSize(rhs[2].toSize());
    }
    else if (method == "setInputMean") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setInputMean(rhs[2].toScalar());
    }
    else if (method == "setInputScale") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setInputScale(rhs[2].toScalar());
    }
    else if (method == "setInputCrop") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setInputCrop(rhs[2].toBool());
    }
    else if (method == "setInputSwapRB") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setInputSwapRB(rhs[2].toBool());
    }
    else if (method == "setOutputNames") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setOutputNames(rhs[2].toVector<string>());
    }
    else if (method == "setInputParams") {
        nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs==0);
        double scale = 1.0;
        Size size;
        Scalar mean;
        bool swapRB = false;
        bool crop = false;
        for (int i=2; i<nrhs; i+=2) {
            string key(rhs[i].toString());
            if (key == "Scale")
                scale = rhs[i+1].toDouble();
            else if (key == "Size")
                size = rhs[i+1].toSize();
            else if (key == "Mean")
                mean = rhs[i+1].toScalar();
            else if (key == "SwapRB")
                swapRB = rhs[i+1].toBool();
            else if (key == "Crop")
                crop = rhs[i+1].toBool();
            else
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Unrecognized option %s", key.c_str());
        }
        obj.setInputParams(scale, size, mean, swapRB, crop);
    }
    else if (method == "setPreferableBackend") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setPreferableBackend(static_cast<Backend>(toBackend(rhs[2].toString())));
    }
    else if (method == "setPreferableTarget") {
        nargchk(nrhs==3 && nlhs==0);
        obj.setPreferableTarget(static_cast<Target>(toTarget(rhs[2].toString())));
    }
    else if (method == "enableWinograd") {
        nargchk(nrhs==3 && nlhs==0);
        obj.enableWinograd(rhs[2].toBool());
    }
    else if (method == "enableTF32") {
        nargchk(nrhs==3 && nlhs==0);
        obj.enableTF32(rhs[2].toBool());
    }
    else if (method == "predict") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat frame(rhs[2].toMat());
        vector<Mat> outs;
        obj.predict(frame, outs);
        plhs[0] = MxArray(outs);
    }
    else
        return false;
    return true;
}

} // namespace dnn
} // namespace mexopencv
