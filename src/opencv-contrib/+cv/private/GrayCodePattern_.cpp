/**
 * @file GrayCodePattern_.cpp
 * @brief mex interface for cv::structured_light::GrayCodePattern
 * @ingroup structured_light
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/structured_light.hpp"
using namespace std;
using namespace cv;
using namespace cv::structured_light;

// Persistent objects
namespace {
MxObjectRegistry<GrayCodePattern> obj_;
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
        nargchk(nrhs==4 && nlhs<=1);
        int new_id = obj_.add(GrayCodePattern::create(rhs[2].toInt(), rhs[3].toInt()), "GrayCodePattern");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<GrayCodePattern> obj = obj_.get(id, "GrayCodePattern");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "GrayCodePattern");
    }
    else if (method == "generate") {
        nargchk(nrhs==2 && nlhs<=2);
        vector<Mat> patternImages;
        bool ok = obj->generate(patternImages);
        plhs[0] = MxArray(patternImages);
        if (nlhs > 1)
            plhs[1] = MxArray(ok);
    }
    else if (method == "getNumberOfPatternImages") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(static_cast<double>(obj->getNumberOfPatternImages()));
    }
    else if (method == "setWhiteThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        obj->setWhiteThreshold(static_cast<size_t>(rhs[2].toInt()));
    }
    else if (method == "setBlackThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        obj->setBlackThreshold(static_cast<size_t>(rhs[2].toInt()));
    }
    else if (method == "getImagesForShadowMasks") {
        nargchk(nrhs==2 && nlhs<=2);
        Mat blackImage, whiteImage;
        obj->getImagesForShadowMasks(blackImage, whiteImage);
        plhs[0] = MxArray(blackImage);
        if (nlhs > 1)
            plhs[1] = MxArray(whiteImage);
    }
    else if (method == "getProjPixel") {
        nargchk(nrhs==5 && nlhs<=2);
        vector<Mat> patternImages;
        {
            vector<MxArray> arr(rhs[2].toVector<MxArray>());
            patternImages.reserve(arr.size());
            for (size_t i=0; i<arr.size(); ++i)
                patternImages.push_back(arr[i].toMat());
        }
        int x = rhs[3].toInt();
        int y = rhs[4].toInt();
        Point projPix;
        bool ok = obj->getProjPixel(patternImages, x, y, projPix);
        plhs[0] = MxArray(ok);
        if (nlhs > 1)
            plhs[1] = MxArray(projPix);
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
