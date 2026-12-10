/**
 * @file Pose3D_.cpp
 * @brief mex interface for cv::ppf_match_3d::Pose3D
 * @ingroup surface_matching
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/surface_matching.hpp"
using namespace std;
using namespace cv;
using namespace cv::ppf_match_3d;

// Persistent objects
namespace {
MxObjectRegistry<Pose3D> obj_;

/** Validate a dense 2-D vector of exactly n elements. */
void validateVectorLength(const MxArray& arr, mwSize n, const char *name)
{
    validateDenseReal(arr, name);
    if (arr.ndims() != 2 || arr.numel() != n)
        mexErrMsgIdAndTxt("mexopencv:error",
            "%s must be a %d-element vector", name, static_cast<int>(n));
}

Matx44d toMatx44d(const MxArray& arr)
{
    validateMatrixShape(arr, 4, 4, "pose");
    Mat m(arr.toMat(CV_64F));
    Matx44d P;
    for (int i=0; i<4; ++i)
        for (int j=0; j<4; ++j)
            P(i,j) = m.at<double>(i,j);
    return P;
}
Matx33d toMatx33d(const MxArray& arr)
{
    validateMatrixShape(arr, 3, 3, "rotation");
    Mat m(arr.toMat(CV_64F));
    Matx33d R;
    for (int i=0; i<3; ++i)
        for (int j=0; j<3; ++j)
            R(i,j) = m.at<double>(i,j);
    return R;
}
Vec3d toVec3d(const MxArray& arr)
{
    validateVectorLength(arr, 3, "translation");
    Mat m(arr.toMat(CV_64F));
    Vec3d v;
    for (int i=0; i<3; ++i)
        v[i] = m.at<double>(i);
    return v;
}
Vec4d toVec4d(const MxArray& arr)
{
    validateVectorLength(arr, 4, "quaternion");
    Mat m(arr.toMat(CV_64F));
    Vec4d v;
    for (int i=0; i<4; ++i)
        v[i] = m.at<double>(i);
    return v;
}
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=2);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs<=5 && nlhs==1);
        int new_id = 0;
        if (nrhs == 2)
            new_id = obj_.add(makePtr<Pose3D>(), "Pose3D");
        else if (nrhs == 3)
            new_id = obj_.add(makePtr<Pose3D>(rhs[2].toDouble()), "Pose3D");
        else if (nrhs == 4) {
            const int modelIndex = rhs[3].toInt();
            if (modelIndex < 0)
                mexErrMsgIdAndTxt("mexopencv:error",
                    "ModelIndex must be non-negative");
            new_id = obj_.add(makePtr<Pose3D>(rhs[2].toDouble(),
                static_cast<size_t>(modelIndex)), "Pose3D");
        }
        else {
            const int modelIndex = rhs[3].toInt();
            const int numVotes = rhs[4].toInt();
            if (modelIndex < 0 || numVotes < 0)
                mexErrMsgIdAndTxt("mexopencv:error",
                    "ModelIndex and NumVotes must be non-negative");
            new_id = obj_.add(makePtr<Pose3D>(rhs[2].toDouble(),
                static_cast<size_t>(modelIndex),
                static_cast<size_t>(numVotes)), "Pose3D");
        }
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<Pose3D> obj = obj_.get(id, "Pose3D");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Pose3D");
    }
    else if (method == "updatePose") {
        nargchk((nrhs==3 || nrhs==4) && nlhs==0);
        if (nrhs == 3) {
            Matx44d P(toMatx44d(rhs[2]));
            obj->updatePose(P);
        }
        else {
            Matx33d R(toMatx33d(rhs[2]));
            Vec3d t(toVec3d(rhs[3]));
            obj->updatePose(R, t);
        }
    }
    else if (method == "updatePoseQuat") {
        nargchk(nrhs==4 && nlhs==0);
        Vec4d Q(toVec4d(rhs[2]));
        Vec3d t(toVec3d(rhs[3]));
        obj->updatePoseQuat(Q, t);
    }
    else if (method == "appendPose") {
        nargchk(nrhs==3 && nlhs==0);
        Matx44d P(toMatx44d(rhs[2]));
        obj->appendPose(P);
    }
    else if (method == "printPose") {
        nargchk(nrhs==2 && nlhs==0);
        obj->printPose();
    }
    else if (method == "getPose") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(4, 4, CV_64F);
        for (int i=0; i<4; ++i)
            for (int j=0; j<4; ++j)
                m.at<double>(i,j) = obj->pose(i,j);
        plhs[0] = MxArray(m);
    }
    else if (method == "getAlpha") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->alpha); }
    else if (method == "getResidual") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->residual); }
    else if (method == "getAngle") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->angle); }
    else if (method == "getModelIndex") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<double>(obj->modelIndex)); }
    else if (method == "getNumVotes") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(static_cast<double>(obj->numVotes)); }
    else if (method == "getT") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->t); }
    else if (method == "getQ") { nargchk(nrhs==2 && nlhs<=1); plhs[0] = MxArray(obj->q); }
    else if (method == "setPose") {
        nargchk(nrhs==3 && nlhs==0);
        obj->pose = toMatx44d(rhs[2]);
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
