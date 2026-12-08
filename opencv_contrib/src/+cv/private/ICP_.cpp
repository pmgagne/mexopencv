/**
 * @file ICP_.cpp
 * @brief mex interface for cv::ppf_match_3d::ICP
 * @ingroup surface_matching
 */
#include "mexopencv.hpp"
#include "opencv2/surface_matching.hpp"
using namespace std;
using namespace cv;
using namespace cv::ppf_match_3d;

// Persistent objects
namespace {
/// Last object id to allocate
int last_id = 0;
/// Object container
map<int,Ptr<ICP> > obj_;
}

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
    nargchk(nrhs>=2 && nlhs<=3);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // Constructor is called. Create a new object from argument
    if (method == "new") {
        nargchk(nrhs>=3 && nrhs<=8 && nlhs<=1);
        int iterations = rhs[2].toInt();
        float tolerence = (nrhs > 3) ? rhs[3].toFloat() : 0.05f;
        float rejectionScale = (nrhs > 4) ? rhs[4].toFloat() : 2.5f;
        int numLevels = (nrhs > 5) ? rhs[5].toInt() : 6;
        int sampleType = (nrhs > 6) ? rhs[6].toInt()
            : static_cast<int>(ICP::ICP_SAMPLING_TYPE_UNIFORM);
        int numMaxCorr = (nrhs > 7) ? rhs[7].toInt() : 1;
        obj_[++last_id] = makePtr<ICP>(iterations, tolerence, rejectionScale,
            numLevels, sampleType, numMaxCorr);
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    // Big operation switch
    Ptr<ICP> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
    }
    else if (method == "registerModelToScene") {
        nargchk(nrhs==4 && nlhs<=3);
        Mat srcPC(rhs[2].toMat(CV_32F)), dstPC(rhs[3].toMat(CV_32F));
        double residual = 0;
        Matx44d pose;
        int retval = obj->registerModelToScene(srcPC, dstPC, residual, pose);
        plhs[0] = MxArray(retval);
        if (nlhs > 1)
            plhs[1] = MxArray(residual);
        if (nlhs > 2)
            plhs[2] = MxArray(pose);
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
