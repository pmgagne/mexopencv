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
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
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
            if (nrhs == 3)
                obj = makePtr<ColorGradient>();
            else
                obj = ColorGradient::create(rhs[3].toFloat(),
                    static_cast<size_t>(rhs[4].toInt()), rhs[5].toFloat());
        }
        else if (type == "DepthNormal") {
            if (nrhs == 3)
                obj = makePtr<DepthNormal>();
            else
                obj = DepthNormal::create(rhs[3].toInt(), rhs[4].toInt(),
                    static_cast<size_t>(rhs[5].toInt()), rhs[6].toInt());
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized modality type %s", type.c_str());
        id = mexopencv::rgbd::addModality(obj);
        plhs[0] = MxArray(id);
        mexLock();
        return;
    }

    // Big operation switch
    Ptr<Modality> obj = mexopencv::rgbd::getModality(id);
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        mexopencv::rgbd::eraseModality(id);
        mexUnlock();
    }
    else if (method == "name") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->name());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
