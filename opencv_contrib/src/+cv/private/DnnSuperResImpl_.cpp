/**
 * @file DnnSuperResImpl_.cpp
 * @brief mex interface for cv::dnn_superres::DnnSuperResImpl
 * @ingroup dnn_superres
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/dnn_superres.hpp"
using namespace std;
using namespace cv;
using namespace cv::dnn_superres;

// Persistent objects
namespace {
MxObjectRegistry<DnnSuperResImpl> obj_;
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
        nargchk(nrhs==2 && nlhs<=1);
        int new_id = obj_.add(DnnSuperResImpl::create(), "DnnSuperResImpl");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<DnnSuperResImpl> obj = obj_.get(id, "DnnSuperResImpl");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "DnnSuperResImpl");
    }
    else if (method == "readModel") {
        nargchk(nrhs==3 && nlhs==0);
        obj->readModel(rhs[2].toString());
    }
    else if (method == "setModel") {
        nargchk(nrhs==4 && nlhs==0);
        obj->setModel(rhs[2].toString(), rhs[3].toInt());
    }
    else if (method == "setPreferableBackend") {
        nargchk(nrhs==3 && nlhs==0);
        obj->setPreferableBackend(rhs[2].toInt());
    }
    else if (method == "setPreferableTarget") {
        nargchk(nrhs==3 && nlhs==0);
        obj->setPreferableTarget(rhs[2].toInt());
    }
    else if (method == "upsample") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat img(rhs[2].toMat()), result;
        obj->upsample(img, result);
        plhs[0] = MxArray(result);
    }
    else if (method == "upsampleMultioutput") {
        nargchk(nrhs==5 && nlhs<=1);
        Mat img(rhs[2].toMat());
        vector<int> scale_factors(rhs[3].toVector<int>());
        vector<string> node_names(rhs[4].toVector<string>());
        vector<Mat> imgs;
        obj->upsampleMultioutput(img, imgs, scale_factors, node_names);
        plhs[0] = MxArray(imgs);
    }
    else if (method == "getScale") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->getScale());
    }
    else if (method == "getAlgorithm") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->getAlgorithm());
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
