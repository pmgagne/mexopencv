/**
 * @file BIF_.cpp
 * @brief mex interface for cv::face::BIF
 * @ingroup face
 * @author Amro
 * @date 2017
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/face/bif.hpp"
using namespace std;
using namespace cv;
using namespace cv::face;

namespace {
// Persistent objects
MxObjectRegistry<BIF> obj_;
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
        nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=1);
        int num_bands = 8;
        int num_rotations = 12;
        for (int i=2; i<nrhs; i+=2) {
            string key(rhs[i].toString());
            if (key == "NumBands")
                num_bands = rhs[i+1].toInt();
            else if (key == "NumRotations")
                num_rotations = rhs[i+1].toInt();
            else
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Unrecognized option %s", key.c_str());
        }
        int new_id = obj_.add(BIF::create(num_bands, num_rotations), "BIF");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<BIF> obj = obj_.get(id, "BIF");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "BIF");
    }
    else if (method == "clear") {
        nargchk(nrhs==2 && nlhs==0);
        obj->clear();
    }
    else if (method == "load") {
        nargchk(nrhs>=3 && (nrhs%2)==1 && nlhs==0);
        string objname;
        bool loadFromString = false;
        for (int i=3; i<nrhs; i+=2) {
            string key(rhs[i].toString());
            if (key == "ObjName")
                objname = rhs[i+1].toString();
            else if (key == "FromString")
                loadFromString = rhs[i+1].toBool();
            else
                mexErrMsgIdAndTxt("mexopencv:error",
                    "Unrecognized option %s", key.c_str());
        }
        Ptr<BIF> loaded = (loadFromString ?
            Algorithm::loadFromString<BIF>(rhs[2].toString(), objname) :
            Algorithm::load<BIF>(rhs[2].toString(), objname));
        obj_.replace(id, loaded, "BIF");
    }
    else if (method == "save") {
        nargchk(nrhs==3 && nlhs==0);
        obj->save(rhs[2].toString());
    }
    else if (method == "empty") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->empty());
    }
    else if (method == "getDefaultName") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->getDefaultName());
    }
    else if (method == "compute") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat image(rhs[2].toMat(CV_32F)),
            features;
        obj->compute(image, features);
        plhs[0] = MxArray(features);
    }
    else if (method == "get") {
        nargchk(nrhs==3 && nlhs<=1);
        string prop(rhs[2].toString());
        if (prop == "NumBands")
            plhs[0] = MxArray(obj->getNumBands());
        else if (prop == "NumRotations")
            plhs[0] = MxArray(obj->getNumRotations());
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized property %s", prop.c_str());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized operation %s", method.c_str());
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
