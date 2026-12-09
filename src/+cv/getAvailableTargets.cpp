/**
 * @file getAvailableTargets.cpp
 * @brief mex interface for cv::dnn::getAvailableTargets
 * @ingroup dnn
 */
#include "mexopencv.hpp"
#include "opencv2/dnn.hpp"
using namespace std;
using namespace cv;
using namespace cv::dnn;

namespace {
/// Computation backends for option processing
const ConstMap<string,int> BackendsMap = ConstMap<string,int>
    ("Default",         cv::dnn::DNN_BACKEND_DEFAULT)
    ("InferenceEngine", cv::dnn::DNN_BACKEND_INFERENCE_ENGINE)
    ("OpenCV",          cv::dnn::DNN_BACKEND_OPENCV)
    ("VKCOM",           cv::dnn::DNN_BACKEND_VKCOM)
    ("CUDA",            cv::dnn::DNN_BACKEND_CUDA)
    ("WebNN",           cv::dnn::DNN_BACKEND_WEBNN)
    ("TIMVX",           cv::dnn::DNN_BACKEND_TIMVX)
    ("CANN",            cv::dnn::DNN_BACKEND_CANN);

/// Computation target devices for option processing
const ConstMap<int,string> TargetsInvMap = ConstMap<int,string>
    (cv::dnn::DNN_TARGET_CPU,         "CPU")
    (cv::dnn::DNN_TARGET_OPENCL,      "OpenCL")
    (cv::dnn::DNN_TARGET_OPENCL_FP16, "OpenCL_FP16")
    (cv::dnn::DNN_TARGET_MYRIAD,      "Myriad")
    (cv::dnn::DNN_TARGET_VULKAN,      "Vulkan")
    (cv::dnn::DNN_TARGET_FPGA,        "FPGA")
    (cv::dnn::DNN_TARGET_CUDA,        "CUDA")
    (cv::dnn::DNN_TARGET_CUDA_FP16,   "CUDA_FP16")
    (cv::dnn::DNN_TARGET_HDDL,        "HDDL")
    (cv::dnn::DNN_TARGET_NPU,         "NPU")
    (cv::dnn::DNN_TARGET_CPU_FP16,    "CPU_FP16");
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
    nargchk(nrhs==1 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Process
    Backend be = static_cast<Backend>(BackendsMap[rhs[0].toString()]);
    vector<Target> targets(getAvailableTargets(be));
    vector<MxArray> arr;
    arr.reserve(targets.size());
    for (size_t i = 0; i < targets.size(); ++i)
        arr.push_back(MxArray(TargetsInvMap[targets[i]]));
    plhs[0] = MxArray(arr);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
