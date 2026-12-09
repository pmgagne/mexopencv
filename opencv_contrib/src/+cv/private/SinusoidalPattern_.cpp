/**
 * @file SinusoidalPattern_.cpp
 * @brief mex interface for cv::structured_light::SinusoidalPattern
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
MxObjectRegistry<SinusoidalPattern> obj_;

/// Convert an MxArray (cell of Mats or a single Mat) to vector<Mat>
vector<Mat> toVectorMat(const MxArray& arr)
{
    vector<Mat> v;
    if (arr.isCell()) {
        vector<MxArray> a(arr.toVector<MxArray>());
        v.reserve(a.size());
        for (size_t i = 0; i < a.size(); ++i)
            v.push_back(a[i].toMat());
    }
    else if (!arr.isEmpty())
        v.push_back(arr.toMat());
    return v;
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
        nargchk(nrhs==2 && nlhs<=1);
        int new_id = obj_.add(SinusoidalPattern::create(
            makePtr<SinusoidalPattern::Params>()), "SinusoidalPattern");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<SinusoidalPattern> obj = obj_.get(id, "SinusoidalPattern");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "SinusoidalPattern");
    }
    else if (method == "computePhaseMap") {
        nargchk(nrhs>=3 && nrhs<=5 && nlhs<=2);
        vector<Mat> patternImages(toVectorMat(rhs[2]));
        Mat shadowMask, wrappedPhaseMap;
        if (nrhs > 3 && !rhs[3].isEmpty()) shadowMask = rhs[3].toMat();
        Mat fundamental;
        if (nrhs > 4 && !rhs[4].isEmpty()) fundamental = rhs[4].toMat();
        obj->computePhaseMap(patternImages, wrappedPhaseMap, shadowMask, fundamental);
        plhs[0] = MxArray(wrappedPhaseMap);
        if (nlhs > 1)
            plhs[1] = MxArray(shadowMask);
    }
    else if (method == "unwrapPhaseMap") {
        nargchk(nrhs>=4 && nrhs<=5 && nlhs<=2);
        Mat wrappedPhaseMap(rhs[2].toMat());
        Size camSize(rhs[3].toSize());
        Mat shadowMask, unwrappedPhaseMap;
        if (nrhs > 4 && !rhs[4].isEmpty()) shadowMask = rhs[4].toMat();
        obj->unwrapPhaseMap(wrappedPhaseMap, unwrappedPhaseMap, camSize, shadowMask);
        plhs[0] = MxArray(unwrappedPhaseMap);
        if (nlhs > 1)
            plhs[1] = MxArray(shadowMask);
    }
    else if (method == "findProCamMatches") {
        nargchk(nrhs==4 && nlhs<=1);
        Mat projUnwrappedPhaseMap(rhs[2].toMat());
        Mat camUnwrappedPhaseMap(rhs[3].toMat());
        vector<Mat> matches;
        obj->findProCamMatches(projUnwrappedPhaseMap, camUnwrappedPhaseMap, matches);
        plhs[0] = MxArray(matches);
    }
    else if (method == "computeDataModulationTerm") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        vector<Mat> patternImages(toVectorMat(rhs[2]));
        Mat dataModulationTerm;
        Mat shadowMask;
        if (nrhs > 3 && !rhs[3].isEmpty()) shadowMask = rhs[3].toMat();
        obj->computeDataModulationTerm(patternImages, dataModulationTerm, shadowMask);
        plhs[0] = MxArray(dataModulationTerm);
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
