/**
 * @file Modality_.cpp
 * @brief mex interface for cv::linemod modalities (ColorGradient, DepthNormal)
 * @ingroup rgbd
 */
#include "mexopencv.hpp"
#include "mexopencv_rgbd.hpp"
#include "opencv2/rgbd/linemod.hpp"
using namespace std;
using namespace cv;
using namespace cv::linemod;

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
        nargchk(nrhs>=3 && nlhs<=1);
        string type(rhs[2].toString());
        Ptr<Modality> obj;
        if (type == "ColorGradient") {
            // default: id, method, type ; full: + weak, num_features, strong
            nargchk(nrhs==3 || nrhs==6);
            if (nrhs == 3)
                obj = makePtr<ColorGradient>();
            else {
                const int num_features = rhs[4].toInt();
                if (num_features < 0)
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "num_features must be non-negative");
                obj = ColorGradient::create(rhs[3].toFloat(),
                    static_cast<size_t>(num_features), rhs[5].toFloat());
            }
        }
        else if (type == "DepthNormal") {
            // default: id, method, type ; full: + 4 explicit parameters
            nargchk(nrhs==3 || nrhs==7);
            if (nrhs == 3)
                obj = makePtr<DepthNormal>();
            else {
                const int num_features = rhs[5].toInt();
                if (num_features < 0)
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "num_features must be non-negative");
                obj = DepthNormal::create(rhs[3].toInt(), rhs[4].toInt(),
                    static_cast<size_t>(num_features), rhs[6].toInt());
            }
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized modality type %s", type.c_str());
        id = mexopencv::rgbd::addModality(obj);
        plhs[0] = MxArray(id);
        return;
    }

    // Big operation switch
    Ptr<Modality> obj = mexopencv::rgbd::getModality(id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        mexopencv::rgbd::eraseModality(id);
    }
    else if (method == "name") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->name());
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
