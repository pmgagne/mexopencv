/**
 * @file Volume_.cpp
 * @brief mex interface for the cv::Volume family (ptcloud)
 * @ingroup ptcloud
 *
 * cv::VolumeSettings is passed into cv::Volume, so both share one object map.
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

// Persistent objects (shared id space, type tags: 0 settings, 1 volume)
namespace {
MxMultiObjectRegistry obj_;
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=3);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs>=3 && nlhs<=1);
        string type(rhs[2].toString());
        int new_id = 0;
        if (type == "Settings") {
            nargchk(nrhs<=4);
            int vtype = (nrhs > 3) ? rhs[3].toInt() : 0;
            new_id = obj_.add(0, makePtr<VolumeSettings>(
                static_cast<VolumeType>(vtype)), "Settings");
        }
        else if (type == "Volume") {
            nargchk(nrhs<=5);
            int vtype = (nrhs > 3) ? rhs[3].toInt() : 0;
            Ptr<VolumeSettings> s;
            if (nrhs > 4) {
                s = obj_.get<VolumeSettings>(rhs[4].toInt(), 0,
                    "Settings");
            }
            if (s.empty())
                new_id = obj_.add(1, makePtr<Volume>(
                    static_cast<VolumeType>(vtype),
                    VolumeSettings(static_cast<VolumeType>(vtype))), "Volume");
            else
                new_id = obj_.add(1, makePtr<Volume>(
                    static_cast<VolumeType>(vtype), *s), "Volume");
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized type %s", type.c_str());
        plhs[0] = MxArray(new_id);
        return;
    }

    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Object");
        return;
    }

    int t = obj_.typeOf(id);
    if (t == 0) {
        Ptr<VolumeSettings> obj =
            obj_.get<VolumeSettings>(id, 0, "Settings");
        if (false) {}
        else if (method == "setIntegrateWidth") { nargchk(nrhs==3 && nlhs==0); obj->setIntegrateWidth(rhs[2].toInt()); }
        else if (method == "getIntegrateWidth") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getIntegrateWidth())); }
        else if (method == "setIntegrateHeight") { nargchk(nrhs==3 && nlhs==0); obj->setIntegrateHeight(rhs[2].toInt()); }
        else if (method == "getIntegrateHeight") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getIntegrateHeight())); }
        else if (method == "setRaycastWidth") { nargchk(nrhs==3 && nlhs==0); obj->setRaycastWidth(rhs[2].toInt()); }
        else if (method == "getRaycastWidth") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getRaycastWidth())); }
        else if (method == "setRaycastHeight") { nargchk(nrhs==3 && nlhs==0); obj->setRaycastHeight(rhs[2].toInt()); }
        else if (method == "getRaycastHeight") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getRaycastHeight())); }
        else if (method == "setDepthFactor") { nargchk(nrhs==3 && nlhs==0); obj->setDepthFactor(rhs[2].toFloat()); }
        else if (method == "getDepthFactor") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getDepthFactor())); }
        else if (method == "setVoxelSize") { nargchk(nrhs==3 && nlhs==0); obj->setVoxelSize(rhs[2].toFloat()); }
        else if (method == "getVoxelSize") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getVoxelSize())); }
        else if (method == "setTsdfTruncateDistance") { nargchk(nrhs==3 && nlhs==0); obj->setTsdfTruncateDistance(rhs[2].toFloat()); }
        else if (method == "getTsdfTruncateDistance") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getTsdfTruncateDistance())); }
        else if (method == "setGradientDeltaFactor") { nargchk(nrhs==3 && nlhs==0); obj->setGradientDeltaFactor(rhs[2].toFloat()); }
        else if (method == "getGradientDeltaFactor") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getGradientDeltaFactor())); }
        else if (method == "setVolumeUnitHideThreshold") { nargchk(nrhs==3 && nlhs==0); obj->setVolumeUnitHideThreshold(rhs[2].toInt()); }
        else if (method == "getVolumeUnitHideThreshold") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getVolumeUnitHideThreshold())); }
        else if (method == "setMaxDepth") { nargchk(nrhs==3 && nlhs==0); obj->setMaxDepth(rhs[2].toFloat()); }
        else if (method == "getMaxDepth") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxDepth())); }
        else if (method == "setMaxWeight") { nargchk(nrhs==3 && nlhs==0); obj->setMaxWeight(rhs[2].toInt()); }
        else if (method == "getMaxWeight") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxWeight())); }
        else if (method == "setRaycastStepFactor") { nargchk(nrhs==3 && nlhs==0); obj->setRaycastStepFactor(rhs[2].toFloat()); }
        else if (method == "getRaycastStepFactor") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getRaycastStepFactor())); }
        else if (method == "setVolumePose") { nargchk(nrhs==3 && nlhs==0); obj->setVolumePose(rhs[2].toMat()); }
        else if (method == "getVolumePose") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getVolumePose(v); plhs[0] = MxArray(v); }
        else if (method == "setVolumeResolution") { nargchk(nrhs==3 && nlhs==0); obj->setVolumeResolution(rhs[2].toMat()); }
        else if (method == "getVolumeResolution") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getVolumeResolution(v); plhs[0] = MxArray(v); }
        else if (method == "getVolumeStrides") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getVolumeStrides(v); plhs[0] = MxArray(v); }
        else if (method == "setCameraIntegrateIntrinsics") { nargchk(nrhs==3 && nlhs==0); obj->setCameraIntegrateIntrinsics(rhs[2].toMat()); }
        else if (method == "getCameraIntegrateIntrinsics") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getCameraIntegrateIntrinsics(v); plhs[0] = MxArray(v); }
        else if (method == "setCameraRaycastIntrinsics") { nargchk(nrhs==3 && nlhs==0); obj->setCameraRaycastIntrinsics(rhs[2].toMat()); }
        else if (method == "getCameraRaycastIntrinsics") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getCameraRaycastIntrinsics(v); plhs[0] = MxArray(v); }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 1) {
        Ptr<Volume> obj = obj_.get<Volume>(id, 1, "Volume");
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
            nargchk(nrhs==3 && nlhs>=1 && nlhs<=2);
            Mat cameraPose(rhs[2].toMat()), points, normals;
            obj->raycast(cameraPose, points, normals);
            plhs[0] = MxArray(points);
            if (nlhs > 1) plhs[1] = MxArray(normals);
        }
        else if (method == "raycastEx") {
            // id, method, cameraPose, height, width, K
            nargchk(nrhs==6 && nlhs>=1 && nlhs<=2);
            Mat cameraPose(rhs[2].toMat());
            int height = rhs[3].toInt();
            int width = rhs[4].toInt();
            Mat K(rhs[5].toMat()), points, normals;
            obj->raycast(cameraPose, height, width, K, points, normals);
            plhs[0] = MxArray(points);
            if (nlhs > 1) plhs[1] = MxArray(normals);
        }
        else if (method == "fetchNormals") {
            nargchk(nrhs==3 && nlhs==1);
            Mat points(rhs[2].toMat()), normals;
            obj->fetchNormals(points, normals);
            plhs[0] = MxArray(normals);
        }
        else if (method == "fetchPointsNormals") {
            nargchk(nrhs==2 && nlhs>=1 && nlhs<=2);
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
            nargchk(nrhs==2 && nlhs==1);
            plhs[0] = MxArray(static_cast<double>(obj->getVisibleBlocks()));
        }
        else if (method == "getTotalVolumeUnits") {
            nargchk(nrhs==2 && nlhs==1);
            plhs[0] = MxArray(static_cast<double>(obj->getTotalVolumeUnits()));
        }
        else if (method == "setEnableGrowth") {
            nargchk(nrhs==3 && nlhs==0);
            obj->setEnableGrowth(rhs[2].toBool());
        }
        else if (method == "getEnableGrowth") {
            nargchk(nrhs==2 && nlhs==1);
            plhs[0] = MxArray(obj->getEnableGrowth());
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
