/**
 * @file Volume_.cpp
 * @brief mex interface for the cv::Volume family (ptcloud)
 * @ingroup ptcloud
 *
 * cv::VolumeSettings is passed into cv::Volume, so both share one object map.
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
int last_id = 0;
map<int,int> type_;                              // 0 settings, 1 volume
map<int,Ptr<VolumeSettings> > settings_;
map<int,Ptr<Volume> > volumes_;
}

/**
 * Main entry called from Matlab
 */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=3);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs>=3 && nlhs<=1);
        string type(rhs[2].toString());
        if (type == "Settings") {
            nargchk(nrhs<=4);
            int vtype = (nrhs > 3) ? rhs[3].toInt() : 0;
            settings_[++last_id] = makePtr<VolumeSettings>(
                static_cast<VolumeType>(vtype));
            type_[last_id] = 0;
        }
        else if (type == "Volume") {
            nargchk(nrhs<=5);
            int vtype = (nrhs > 3) ? rhs[3].toInt() : 0;
            Ptr<VolumeSettings> s;
            if (nrhs > 4) {
                int sid = rhs[4].toInt();
                s = settings_[sid];
                if (s.empty())
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "Settings not found id=%d", sid);
            }
            if (s.empty())
                volumes_[++last_id] = makePtr<Volume>(
                    static_cast<VolumeType>(vtype),
                    VolumeSettings(static_cast<VolumeType>(vtype)));
            else
                volumes_[++last_id] = makePtr<Volume>(
                    static_cast<VolumeType>(vtype), *s);
            type_[last_id] = 1;
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized type %s", type.c_str());
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        int t = type_[id];
        if (t == 0) settings_.erase(id);
        else if (t == 1) volumes_.erase(id);
        type_.erase(id);
        mexUnlock();
        return;
    }

    int t = type_[id];
    if (t == 0) {
        Ptr<VolumeSettings> obj = settings_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
        if (false) {}
        else if (method == "setIntegrateWidth") { obj->setIntegrateWidth(rhs[2].toInt()); }
        else if (method == "getIntegrateWidth") { plhs[0] = MxArray(static_cast<double>(obj->getIntegrateWidth())); }
        else if (method == "setIntegrateHeight") { obj->setIntegrateHeight(rhs[2].toInt()); }
        else if (method == "getIntegrateHeight") { plhs[0] = MxArray(static_cast<double>(obj->getIntegrateHeight())); }
        else if (method == "setRaycastWidth") { obj->setRaycastWidth(rhs[2].toInt()); }
        else if (method == "getRaycastWidth") { plhs[0] = MxArray(static_cast<double>(obj->getRaycastWidth())); }
        else if (method == "setRaycastHeight") { obj->setRaycastHeight(rhs[2].toInt()); }
        else if (method == "getRaycastHeight") { plhs[0] = MxArray(static_cast<double>(obj->getRaycastHeight())); }
        else if (method == "setDepthFactor") { obj->setDepthFactor(rhs[2].toFloat()); }
        else if (method == "getDepthFactor") { plhs[0] = MxArray(static_cast<double>(obj->getDepthFactor())); }
        else if (method == "setVoxelSize") { obj->setVoxelSize(rhs[2].toFloat()); }
        else if (method == "getVoxelSize") { plhs[0] = MxArray(static_cast<double>(obj->getVoxelSize())); }
        else if (method == "setTsdfTruncateDistance") { obj->setTsdfTruncateDistance(rhs[2].toFloat()); }
        else if (method == "getTsdfTruncateDistance") { plhs[0] = MxArray(static_cast<double>(obj->getTsdfTruncateDistance())); }
        else if (method == "setGradientDeltaFactor") { obj->setGradientDeltaFactor(rhs[2].toFloat()); }
        else if (method == "getGradientDeltaFactor") { plhs[0] = MxArray(static_cast<double>(obj->getGradientDeltaFactor())); }
        else if (method == "setVolumeUnitHideThreshold") { obj->setVolumeUnitHideThreshold(rhs[2].toInt()); }
        else if (method == "getVolumeUnitHideThreshold") { plhs[0] = MxArray(static_cast<double>(obj->getVolumeUnitHideThreshold())); }
        else if (method == "setMaxDepth") { obj->setMaxDepth(rhs[2].toFloat()); }
        else if (method == "getMaxDepth") { plhs[0] = MxArray(static_cast<double>(obj->getMaxDepth())); }
        else if (method == "setMaxWeight") { obj->setMaxWeight(rhs[2].toInt()); }
        else if (method == "getMaxWeight") { plhs[0] = MxArray(static_cast<double>(obj->getMaxWeight())); }
        else if (method == "setRaycastStepFactor") { obj->setRaycastStepFactor(rhs[2].toFloat()); }
        else if (method == "getRaycastStepFactor") { plhs[0] = MxArray(static_cast<double>(obj->getRaycastStepFactor())); }
        else if (method == "setVolumePose") { obj->setVolumePose(rhs[2].toMat()); }
        else if (method == "getVolumePose") { Mat v; obj->getVolumePose(v); plhs[0] = MxArray(v); }
        else if (method == "setVolumeResolution") { obj->setVolumeResolution(rhs[2].toMat()); }
        else if (method == "getVolumeResolution") { Mat v; obj->getVolumeResolution(v); plhs[0] = MxArray(v); }
        else if (method == "getVolumeStrides") { Mat v; obj->getVolumeStrides(v); plhs[0] = MxArray(v); }
        else if (method == "setCameraIntegrateIntrinsics") { obj->setCameraIntegrateIntrinsics(rhs[2].toMat()); }
        else if (method == "getCameraIntegrateIntrinsics") { Mat v; obj->getCameraIntegrateIntrinsics(v); plhs[0] = MxArray(v); }
        else if (method == "setCameraRaycastIntrinsics") { obj->setCameraRaycastIntrinsics(rhs[2].toMat()); }
        else if (method == "getCameraRaycastIntrinsics") { Mat v; obj->getCameraRaycastIntrinsics(v); plhs[0] = MxArray(v); }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 1) {
        Ptr<Volume> obj = volumes_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
        if (method == "integrate") {
            nargchk(nrhs==4 && nlhs==0);
            Mat depth(rhs[2].toMat()), pose(rhs[3].toMat());
            obj->integrate(depth, pose);
        }
        else if (method == "integrateColor") {
            nargchk(nrhs==5 && nlhs==0);
            Mat depth(rhs[2].toMat()), image(rhs[3].toMat()), pose(rhs[4].toMat());
            obj->integrate(depth, image, pose);
        }
        else if (method == "raycast") {
            nargchk(nrhs==3 && nlhs<=2);
            Mat cameraPose(rhs[2].toMat()), points, normals;
            obj->raycast(cameraPose, points, normals);
            plhs[0] = MxArray(points);
            if (nlhs > 1) plhs[1] = MxArray(normals);
        }
        else if (method == "raycastEx") {
            nargchk(nrhs==7 && nlhs<=2);
            Mat cameraPose(rhs[2].toMat());
            int height = rhs[3].toInt();
            int width = rhs[4].toInt();
            Mat K(rhs[5].toMat()), points, normals;
            obj->raycast(cameraPose, height, width, K, points, normals);
            plhs[0] = MxArray(points);
            if (nlhs > 1) plhs[1] = MxArray(normals);
        }
        else if (method == "fetchNormals") {
            nargchk(nrhs==3 && nlhs<=1);
            Mat points(rhs[2].toMat()), normals;
            obj->fetchNormals(points, normals);
            plhs[0] = MxArray(normals);
        }
        else if (method == "fetchPointsNormals") {
            nargchk(nrhs==2 && nlhs<=2);
            Mat points, normals;
            obj->fetchPointsNormals(points, normals);
            plhs[0] = MxArray(points);
            if (nlhs > 1) plhs[1] = MxArray(normals);
        }
        else if (method == "reset") {
            nargchk(nrhs==2 && nlhs==0);
            obj->reset();
        }
        else if (method == "getVisibleBlocks") {
            nargchk(nrhs==2 && nlhs<=1);
            plhs[0] = MxArray(static_cast<double>(obj->getVisibleBlocks()));
        }
        else if (method == "getTotalVolumeUnits") {
            nargchk(nrhs==2 && nlhs<=1);
            plhs[0] = MxArray(static_cast<double>(obj->getTotalVolumeUnits()));
        }
        else if (method == "setEnableGrowth") {
            nargchk(nrhs==3 && nlhs==0);
            obj->setEnableGrowth(rhs[2].toBool());
        }
        else if (method == "getEnableGrowth") {
            nargchk(nrhs==2 && nlhs<=1);
            plhs[0] = MxArray(obj->getEnableGrowth());
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
}
