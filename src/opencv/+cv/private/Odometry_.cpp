/**
 * @file Odometry_.cpp
 * @brief mex interface for the cv::Odometry family (ptcloud)
 * @ingroup ptcloud
 *
 * cv::OdometrySettings and cv::OdometryFrame are value types passed into
 * cv::Odometry, so all three share one object map (a process-wide registry
 * cannot be shared across separately linked MEX files).
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

// Persistent objects (shared id space, type tags: 0 settings, 1 frame, 2 odom)
namespace {
MxMultiObjectRegistry obj_;

/** Return an existing frame or fail before dereferencing a missing handle. */
Ptr<OdometryFrame> lookupFrame(int fid)
{
    return obj_.get<OdometryFrame>(fid, 1, "Frame");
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
        nargchk(nrhs>=3 && nlhs<=1);
        string type(rhs[2].toString());
        int new_id = 0;
        if (type == "Settings") {
            nargchk(nrhs==3);
            new_id = obj_.add(0, makePtr<OdometrySettings>(), "Settings");
        }
        else if (type == "Frame") {
            nargchk(nrhs<=7);
            Mat depth, image, mask, normals;
            if (nrhs > 3 && !rhs[3].isEmpty()) depth = rhs[3].toMat();
            if (nrhs > 4 && !rhs[4].isEmpty()) image = rhs[4].toMat();
            if (nrhs > 5 && !rhs[5].isEmpty()) mask = rhs[5].toMat();
            if (nrhs > 6 && !rhs[6].isEmpty()) normals = rhs[6].toMat();
            new_id = obj_.add(1, makePtr<OdometryFrame>(
                depth, image, mask, normals), "Frame");
        }
        else if (type == "Odometry") {
            nargchk(nrhs>=4 && nrhs<=6);
            OdometryType otype = static_cast<OdometryType>(rhs[3].toInt());
            if (nrhs == 4) {
                new_id = obj_.add(2, makePtr<Odometry>(otype), "Odometry");
            }
            else {
                int sid = rhs[4].toInt();
                int aid = (nrhs > 5) ? rhs[5].toInt() : 0;
                Ptr<OdometrySettings> s =
                    obj_.get<OdometrySettings>(sid, 0, "Settings");
                new_id = obj_.add(2, makePtr<Odometry>(otype, *s,
                    static_cast<OdometryAlgoType>(aid)), "Odometry");
            }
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
        Ptr<OdometrySettings> obj =
            obj_.get<OdometrySettings>(id, 0, "Settings");
        if (false) {}
        else if (method == "setCameraMatrix") { nargchk(nrhs==3 && nlhs==0); Mat v(rhs[2].toMat()); obj->setCameraMatrix(v); }
        else if (method == "getCameraMatrix") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getCameraMatrix(v); plhs[0] = MxArray(v); }
        else if (method == "setIterCounts") { nargchk(nrhs==3 && nlhs==0); Mat v(rhs[2].toMat()); obj->setIterCounts(v); }
        else if (method == "getIterCounts") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getIterCounts(v); plhs[0] = MxArray(v); }
        else if (method == "setMinDepth") { nargchk(nrhs==3 && nlhs==0); obj->setMinDepth(rhs[2].toFloat()); }
        else if (method == "getMinDepth") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMinDepth())); }
        else if (method == "setMaxDepth") { nargchk(nrhs==3 && nlhs==0); obj->setMaxDepth(rhs[2].toFloat()); }
        else if (method == "getMaxDepth") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxDepth())); }
        else if (method == "setMaxDepthDiff") { nargchk(nrhs==3 && nlhs==0); obj->setMaxDepthDiff(rhs[2].toFloat()); }
        else if (method == "getMaxDepthDiff") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxDepthDiff())); }
        else if (method == "setMaxPointsPart") { nargchk(nrhs==3 && nlhs==0); obj->setMaxPointsPart(rhs[2].toFloat()); }
        else if (method == "getMaxPointsPart") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxPointsPart())); }
        else if (method == "setSobelSize") { nargchk(nrhs==3 && nlhs==0); obj->setSobelSize(rhs[2].toInt()); }
        else if (method == "getSobelSize") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getSobelSize())); }
        else if (method == "setSobelScale") { nargchk(nrhs==3 && nlhs==0); obj->setSobelScale(rhs[2].toDouble()); }
        else if (method == "getSobelScale") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(obj->getSobelScale()); }
        else if (method == "setNormalWinSize") { nargchk(nrhs==3 && nlhs==0); obj->setNormalWinSize(rhs[2].toInt()); }
        else if (method == "getNormalWinSize") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getNormalWinSize())); }
        else if (method == "setNormalDiffThreshold") { nargchk(nrhs==3 && nlhs==0); obj->setNormalDiffThreshold(rhs[2].toFloat()); }
        else if (method == "getNormalDiffThreshold") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getNormalDiffThreshold())); }
        else if (method == "setNormalMethod") {
            nargchk(nrhs==3 && nlhs==0);
            obj->setNormalMethod(static_cast<RgbdNormals::RgbdNormalsMethod>(rhs[2].toInt()));
        }
        else if (method == "getNormalMethod") {
            nargchk(nrhs==2 && nlhs==1);
            plhs[0] = MxArray(static_cast<int>(obj->getNormalMethod()));
        }
        else if (method == "setAngleThreshold") { nargchk(nrhs==3 && nlhs==0); obj->setAngleThreshold(rhs[2].toFloat()); }
        else if (method == "getAngleThreshold") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getAngleThreshold())); }
        else if (method == "setMaxTranslation") { nargchk(nrhs==3 && nlhs==0); obj->setMaxTranslation(rhs[2].toFloat()); }
        else if (method == "getMaxTranslation") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxTranslation())); }
        else if (method == "setMaxRotation") { nargchk(nrhs==3 && nlhs==0); obj->setMaxRotation(rhs[2].toFloat()); }
        else if (method == "getMaxRotation") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMaxRotation())); }
        else if (method == "setMinGradientMagnitude") { nargchk(nrhs==3 && nlhs==0); obj->setMinGradientMagnitude(rhs[2].toFloat()); }
        else if (method == "getMinGradientMagnitude") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getMinGradientMagnitude())); }
        else if (method == "setMinGradientMagnitudes") { nargchk(nrhs==3 && nlhs==0); Mat v(rhs[2].toMat()); obj->setMinGradientMagnitudes(v); }
        else if (method == "getMinGradientMagnitudes") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getMinGradientMagnitudes(v); plhs[0] = MxArray(v); }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 1) {
        Ptr<OdometryFrame> obj = obj_.get<OdometryFrame>(id, 1, "Frame");
        if (false) {}
        else if (method == "getImage") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getImage(v); plhs[0] = MxArray(v); }
        else if (method == "getGrayImage") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getGrayImage(v); plhs[0] = MxArray(v); }
        else if (method == "getDepth") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getDepth(v); plhs[0] = MxArray(v); }
        else if (method == "getProcessedDepth") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getProcessedDepth(v); plhs[0] = MxArray(v); }
        else if (method == "getMask") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getMask(v); plhs[0] = MxArray(v); }
        else if (method == "getNormals") { nargchk(nrhs==2 && nlhs==1); Mat v; obj->getNormals(v); plhs[0] = MxArray(v); }
        else if (method == "getPyramidLevels") { nargchk(nrhs==2 && nlhs==1); plhs[0] = MxArray(static_cast<double>(obj->getPyramidLevels())); }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 2) {
        Ptr<Odometry> obj = obj_.get<Odometry>(id, 2, "Odometry");
        if (method == "computeFrames") {
            nargchk(nrhs==4 && nlhs==1);
            Ptr<OdometryFrame> s = lookupFrame(rhs[2].toInt());
            Ptr<OdometryFrame> d = lookupFrame(rhs[3].toInt());
            Mat Rt;
            obj->compute(*s, *d, Rt);
            plhs[0] = MxArray(Rt);
        }
        else if (method == "compute") {
            nargchk((nrhs==4 || nrhs==6) && nlhs==1);
            if (nrhs == 4) {
                Mat src(rhs[2].toMat()), dst(rhs[3].toMat()), Rt;
                obj->compute(src, dst, Rt);
                plhs[0] = MxArray(Rt);
            }
            else {
                Mat srcDepth(rhs[2].toMat()), srcRGB(rhs[3].toMat());
                Mat dstDepth(rhs[4].toMat()), dstRGB(rhs[5].toMat()), Rt;
                obj->compute(srcDepth, srcRGB, dstDepth, dstRGB, Rt);
                plhs[0] = MxArray(Rt);
            }
        }
        else if (method == "prepareFrame") {
            nargchk(nrhs==3 && nlhs==0);
            Ptr<OdometryFrame> f = lookupFrame(rhs[2].toInt());
            obj->prepareFrame(*f);
        }
        else if (method == "prepareFrames") {
            nargchk(nrhs==4 && nlhs==0);
            Ptr<OdometryFrame> s = lookupFrame(rhs[2].toInt());
            Ptr<OdometryFrame> d = lookupFrame(rhs[3].toInt());
            obj->prepareFrames(*s, *d);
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
