/**
 * @file Pose3D_.cpp
 * @brief mex interface for cv::ppf_match_3d::Pose3D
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
map<int,Ptr<Pose3D> > obj_;

Matx44d toMatx44d(const MxArray& arr)
{
    Mat m(arr.toMat(CV_64F));
    Matx44d P;
    for (int i=0; i<4; ++i)
        for (int j=0; j<4; ++j)
            P(i,j) = m.at<double>(i,j);
    return P;
}
Matx33d toMatx33d(const MxArray& arr)
{
    Mat m(arr.toMat(CV_64F));
    Matx33d R;
    for (int i=0; i<3; ++i)
        for (int j=0; j<3; ++j)
            R(i,j) = m.at<double>(i,j);
    return R;
}
Vec3d toVec3d(const MxArray& arr)
{
    Mat m(arr.toMat(CV_64F));
    Vec3d v;
    for (int i=0; i<3; ++i)
        v[i] = m.at<double>(i);
    return v;
}
}

/**
 * Main entry called from Matlab
 */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=2);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs<=5 && nlhs<=1);
        if (nrhs == 2)
            obj_[++last_id] = makePtr<Pose3D>();
        else if (nrhs == 3)
            obj_[++last_id] = makePtr<Pose3D>(rhs[2].toDouble());
        else if (nrhs == 4)
            obj_[++last_id] = makePtr<Pose3D>(rhs[2].toDouble(),
                static_cast<size_t>(rhs[3].toInt()));
        else
            obj_[++last_id] = makePtr<Pose3D>(rhs[2].toDouble(),
                static_cast<size_t>(rhs[3].toInt()),
                static_cast<size_t>(rhs[4].toInt()));
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    Ptr<Pose3D> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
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
        Mat mq(rhs[2].toMat(CV_64F));
        Vec4d Q;
        for (int i=0; i<4; ++i) Q[i] = mq.at<double>(i);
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