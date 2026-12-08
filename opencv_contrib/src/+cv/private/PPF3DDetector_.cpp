/**
 * @file PPF3DDetector_.cpp
 * @brief mex interface for cv::ppf_match_3d::PPF3DDetector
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
map<int,Ptr<PPF3DDetector> > obj_;

/** Convert vector<Pose3DPtr> to struct array */
MxArray toStruct(const vector<Pose3DPtr>& poses)
{
    const char *fields[] = {"pose", "angle", "residual", "alpha"};
    MxArray s = MxArray::Struct(fields, 4, 1, poses.size());
    for (mwIndex i = 0; i < poses.size(); ++i) {
        s.set("pose", MxArray(poses[i]->pose), i);
        s.set("angle", poses[i]->angle, i);
        s.set("residual", poses[i]->residual, i);
        s.set("alpha", poses[i]->alpha, i);
    }
    return s;
}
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
    nargchk(nrhs>=2 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // Constructor is called. Create a new object from argument
    if (method == "new") {
        nargchk(nrhs<=5 && nlhs<=1);
        if (nrhs == 2)
            obj_[++last_id] = makePtr<PPF3DDetector>();
        else {
            double relativeSamplingStep = rhs[2].toDouble();
            double relativeDistanceStep = (nrhs > 3) ? rhs[3].toDouble() : 0.05;
            double numAngles = (nrhs > 4) ? rhs[4].toDouble() : 30.0;
            obj_[++last_id] = makePtr<PPF3DDetector>(
                relativeSamplingStep, relativeDistanceStep, numAngles);
        }
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    // Big operation switch
    Ptr<PPF3DDetector> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
    }
    else if (method == "trainModel") {
        nargchk(nrhs==3 && nlhs==0);
        Mat model(rhs[2].toMat(CV_32F));
        obj->trainModel(model);
    }
    else if (method == "match") {
        nargchk(nrhs>=3 && nrhs<=5 && nlhs<=1);
        Mat scene(rhs[2].toMat(CV_32F));
        double relativeSceneSampleStep = (nrhs > 3) ? rhs[3].toDouble() : 1.0/5.0;
        double relativeSceneDistance = (nrhs > 4) ? rhs[4].toDouble() : 0.03;
        vector<Pose3DPtr> results;
        obj->match(scene, results, relativeSceneSampleStep, relativeSceneDistance);
        plhs[0] = toStruct(results);
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
