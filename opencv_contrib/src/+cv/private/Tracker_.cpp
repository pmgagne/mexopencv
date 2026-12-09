/**
 * @file Tracker_.cpp
 * @brief mex interface for the cv::Tracker family (tracking module)
 * @ingroup tracking
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/video/tracking.hpp"
#include "opencv2/tracking.hpp"
using namespace std;
using namespace cv;
using namespace cv::tracking;

// Persistent objects
namespace {
MxObjectRegistry<Tracker> obj_;
}

namespace {
/// Set a numeric/boolean/string field of a params struct if present
template <typename T>
void setField(const MxArray& s, const char* name, T& out);
template <>
void setField<bool>(const MxArray& s, const char* name, bool& out)
{
    if (s.isField(name)) out = s.at(name).toBool();
}
template <>
void setField<int>(const MxArray& s, const char* name, int& out)
{
    if (s.isField(name)) out = s.at(name).toInt();
}
template <>
void setField<float>(const MxArray& s, const char* name, float& out)
{
    if (s.isField(name)) out = s.at(name).toFloat();
}
template <>
void setField<double>(const MxArray& s, const char* name, double& out)
{
    if (s.isField(name)) out = s.at(name).toDouble();
}
template <>
void setField<string>(const MxArray& s, const char* name, string& out)
{
    if (s.isField(name)) out = s.at(name).toString();
}
template <>
void setField<Scalar>(const MxArray& s, const char* name, Scalar& out)
{
    if (s.isField(name)) out = s.at(name).toScalar();
}

TrackerMIL::Params toMILParams(const MxArray& arr)
{
    TrackerMIL::Params p;
    if (arr.isStruct() && arr.numel()==1) {
        setField(arr, "samplerInitInRadius", p.samplerInitInRadius);
        setField(arr, "samplerInitMaxNegNum", p.samplerInitMaxNegNum);
        setField(arr, "samplerSearchWinSize", p.samplerSearchWinSize);
        setField(arr, "samplerTrackInRadius", p.samplerTrackInRadius);
        setField(arr, "samplerTrackMaxPosNum", p.samplerTrackMaxPosNum);
        setField(arr, "samplerTrackMaxNegNum", p.samplerTrackMaxNegNum);
        setField(arr, "featureSetNumFeatures", p.featureSetNumFeatures);
    }
    return p;
}

TrackerCSRT::Params toCSRTParams(const MxArray& arr)
{
    TrackerCSRT::Params p;
    if (arr.isStruct() && arr.numel()==1) {
        setField(arr, "use_hog", p.use_hog);
        setField(arr, "use_color_names", p.use_color_names);
        setField(arr, "use_gray", p.use_gray);
        setField(arr, "use_rgb", p.use_rgb);
        setField(arr, "use_channel_weights", p.use_channel_weights);
        setField(arr, "use_segmentation", p.use_segmentation);
        setField(arr, "window_function", p.window_function);
        setField(arr, "kaiser_alpha", p.kaiser_alpha);
        setField(arr, "cheb_attenuation", p.cheb_attenuation);
        setField(arr, "template_size", p.template_size);
        setField(arr, "gsl_sigma", p.gsl_sigma);
        setField(arr, "hog_orientations", p.hog_orientations);
        setField(arr, "hog_clip", p.hog_clip);
        setField(arr, "padding", p.padding);
        setField(arr, "filter_lr", p.filter_lr);
        setField(arr, "weights_lr", p.weights_lr);
        setField(arr, "num_hog_channels_used", p.num_hog_channels_used);
        setField(arr, "admm_iterations", p.admm_iterations);
        setField(arr, "histogram_bins", p.histogram_bins);
        setField(arr, "histogram_lr", p.histogram_lr);
        setField(arr, "background_ratio", p.background_ratio);
        setField(arr, "number_of_scales", p.number_of_scales);
        setField(arr, "scale_sigma_factor", p.scale_sigma_factor);
        setField(arr, "scale_model_max_area", p.scale_model_max_area);
        setField(arr, "scale_lr", p.scale_lr);
        setField(arr, "scale_step", p.scale_step);
        setField(arr, "psr_threshold", p.psr_threshold);
    }
    return p;
}

TrackerDaSiamRPN::Params toDaSiamRPNParams(const MxArray& arr)
{
    TrackerDaSiamRPN::Params p;
    if (arr.isStruct() && arr.numel()==1) {
        setField(arr, "model", p.model);
        setField(arr, "kernel_cls1", p.kernel_cls1);
        setField(arr, "kernel_r1", p.kernel_r1);
        setField(arr, "backend", p.backend);
        setField(arr, "target", p.target);
    }
    return p;
}

TrackerNano::Params toNanoParams(const MxArray& arr)
{
    TrackerNano::Params p;
    if (arr.isStruct() && arr.numel()==1) {
        setField(arr, "backbone", p.backbone);
        setField(arr, "neckhead", p.neckhead);
        setField(arr, "backend", p.backend);
        setField(arr, "target", p.target);
    }
    return p;
}

TrackerVit::Params toVitParams(const MxArray& arr)
{
    TrackerVit::Params p;
    if (arr.isStruct() && arr.numel()==1) {
        setField(arr, "net", p.net);
        setField(arr, "backend", p.backend);
        setField(arr, "target", p.target);
        setField(arr, "meanvalue", p.meanvalue);
        setField(arr, "stdvalue", p.stdvalue);
        setField(arr, "tracking_score_threshold", p.tracking_score_threshold);
    }
    return p;
}

TrackerKCF::Params toKCFParams(const MxArray& arr)
{
    TrackerKCF::Params p;
    if (arr.isStruct() && arr.numel()==1) {
        setField(arr, "detect_thresh", p.detect_thresh);
        setField(arr, "sigma", p.sigma);
        setField(arr, "lambda", p.lambda);
        setField(arr, "interp_factor", p.interp_factor);
        setField(arr, "output_sigma_factor", p.output_sigma_factor);
        setField(arr, "pca_learning_rate", p.pca_learning_rate);
        setField(arr, "resize", p.resize);
        setField(arr, "split_coeff", p.split_coeff);
        setField(arr, "wrap_kernel", p.wrap_kernel);
        setField(arr, "compress_feature", p.compress_feature);
        setField(arr, "max_patch_size", p.max_patch_size);
        setField(arr, "compressed_size", p.compressed_size);
        setField(arr, "desc_pca", p.desc_pca);
        setField(arr, "desc_npca", p.desc_npca);
    }
    return p;
}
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
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        string type(rhs[2].toString());
        bool hasParams = (nrhs > 3);
        Ptr<Tracker> obj;
        if (type == "MIL")
            obj = TrackerMIL::create(hasParams ?
                toMILParams(rhs[3]) : TrackerMIL::Params());
        else if (type == "CSRT")
            obj = TrackerCSRT::create(hasParams ?
                toCSRTParams(rhs[3]) : TrackerCSRT::Params());
        else if (type == "KCF")
            obj = TrackerKCF::create(hasParams ?
                toKCFParams(rhs[3]) : TrackerKCF::Params());
        else if (type == "DaSiamRPN")
            obj = TrackerDaSiamRPN::create(hasParams ?
                toDaSiamRPNParams(rhs[3]) : TrackerDaSiamRPN::Params());
        else if (type == "Nano")
            obj = TrackerNano::create(hasParams ?
                toNanoParams(rhs[3]) : TrackerNano::Params());
        else if (type == "Vit")
            obj = TrackerVit::create(hasParams ?
                toVitParams(rhs[3]) : TrackerVit::Params());
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized tracker type %s", type.c_str());
        int new_id = obj_.add(obj, "Tracker");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<Tracker> obj = obj_.get(id, "Tracker");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Tracker");
    }
    else if (method == "init") {
        nargchk(nrhs==4 && nlhs==0);
        Mat image(rhs[2].toMat());
        Rect boundingBox(rhs[3].toRect());
        obj->init(image, boundingBox);
    }
    else if (method == "update") {
        nargchk(nrhs==3 && nlhs<=2);
        Mat image(rhs[2].toMat());
        Rect boundingBox;
        bool ok = obj->update(image, boundingBox);
        plhs[0] = MxArray(ok);
        if (nlhs > 1)
            plhs[1] = MxArray(boundingBox);
    }
    else if (method == "getTrackingScore") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->getTrackingScore());
    }
    else if (method == "setInitialMask") {
        nargchk(nrhs==3 && nlhs==0);
        Ptr<TrackerCSRT> p = dynamic_pointer_cast<TrackerCSRT>(obj);
        if (p.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "setInitialMask is only supported for CSRT tracker");
        p->setInitialMask(rhs[2].toMat());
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
