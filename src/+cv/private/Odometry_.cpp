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
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
int last_id = 0;
map<int,int> type_;                              // 0 settings, 1 frame, 2 odometry
map<int,Ptr<OdometrySettings> > settings_;
map<int,Ptr<OdometryFrame> > frames_;
map<int,Ptr<Odometry> > odom_;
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
        nargchk(nrhs>=3 && nlhs<=1);
        string type(rhs[2].toString());
        if (type == "Settings") {
            nargchk(nrhs==3);
            settings_[++last_id] = makePtr<OdometrySettings>();
            type_[last_id] = 0;
        }
        else if (type == "Frame") {
            nargchk(nrhs<=7);
            Mat depth, image, mask, normals;
            if (nrhs > 3 && !rhs[3].isEmpty()) depth = rhs[3].toMat();
            if (nrhs > 4 && !rhs[4].isEmpty()) image = rhs[4].toMat();
            if (nrhs > 5 && !rhs[5].isEmpty()) mask = rhs[5].toMat();
            if (nrhs > 6 && !rhs[6].isEmpty()) normals = rhs[6].toMat();
            frames_[++last_id] = makePtr<OdometryFrame>(depth, image, mask, normals);
            type_[last_id] = 1;
        }
        else if (type == "Odometry") {
            nargchk(nrhs>=4 && nrhs<=6);
            OdometryType otype = static_cast<OdometryType>(rhs[3].toInt());
            if (nrhs == 4) {
                odom_[++last_id] = makePtr<Odometry>(otype);
            }
            else {
                int sid = rhs[4].toInt();
                int aid = (nrhs > 5) ? rhs[5].toInt() : 0;
                Ptr<OdometrySettings> s = settings_[sid];
                if (s.empty())
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "Settings not found id=%d", sid);
                odom_[++last_id] = makePtr<Odometry>(otype, *s,
                    static_cast<OdometryAlgoType>(aid));
            }
            type_[last_id] = 2;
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
        else if (t == 1) frames_.erase(id);
        else if (t == 2) odom_.erase(id);
        type_.erase(id);
        mexUnlock();
        return;
    }

    int t = type_[id];
    if (t == 0) {
        Ptr<OdometrySettings> obj = settings_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
        if (false) {}
        else if (method == "setCameraMatrix") { Mat v(rhs[2].toMat()); obj->setCameraMatrix(v); }
        else if (method == "getCameraMatrix") { Mat v; obj->getCameraMatrix(v); plhs[0] = MxArray(v); }
        else if (method == "setIterCounts") { Mat v(rhs[2].toMat()); obj->setIterCounts(v); }
        else if (method == "getIterCounts") { Mat v; obj->getIterCounts(v); plhs[0] = MxArray(v); }
        else if (method == "setMinDepth") { obj->setMinDepth(rhs[2].toFloat()); }
        else if (method == "getMinDepth") { plhs[0] = MxArray(static_cast<double>(obj->getMinDepth())); }
        else if (method == "setMaxDepth") { obj->setMaxDepth(rhs[2].toFloat()); }
        else if (method == "getMaxDepth") { plhs[0] = MxArray(static_cast<double>(obj->getMaxDepth())); }
        else if (method == "setMaxDepthDiff") { obj->setMaxDepthDiff(rhs[2].toFloat()); }
        else if (method == "getMaxDepthDiff") { plhs[0] = MxArray(static_cast<double>(obj->getMaxDepthDiff())); }
        else if (method == "setMaxPointsPart") { obj->setMaxPointsPart(rhs[2].toFloat()); }
        else if (method == "getMaxPointsPart") { plhs[0] = MxArray(static_cast<double>(obj->getMaxPointsPart())); }
        else if (method == "setSobelSize") { obj->setSobelSize(rhs[2].toInt()); }
        else if (method == "getSobelSize") { plhs[0] = MxArray(static_cast<double>(obj->getSobelSize())); }
        else if (method == "setSobelScale") { obj->setSobelScale(rhs[2].toDouble()); }
        else if (method == "getSobelScale") { plhs[0] = MxArray(obj->getSobelScale()); }
        else if (method == "setNormalWinSize") { obj->setNormalWinSize(rhs[2].toInt()); }
        else if (method == "getNormalWinSize") { plhs[0] = MxArray(static_cast<double>(obj->getNormalWinSize())); }
        else if (method == "setNormalDiffThreshold") { obj->setNormalDiffThreshold(rhs[2].toFloat()); }
        else if (method == "getNormalDiffThreshold") { plhs[0] = MxArray(static_cast<double>(obj->getNormalDiffThreshold())); }
        else if (method == "setNormalMethod") {
            obj->setNormalMethod(static_cast<RgbdNormals::RgbdNormalsMethod>(rhs[2].toInt()));
        }
        else if (method == "getNormalMethod") {
            plhs[0] = MxArray(static_cast<int>(obj->getNormalMethod()));
        }
        else if (method == "setAngleThreshold") { obj->setAngleThreshold(rhs[2].toFloat()); }
        else if (method == "getAngleThreshold") { plhs[0] = MxArray(static_cast<double>(obj->getAngleThreshold())); }
        else if (method == "setMaxTranslation") { obj->setMaxTranslation(rhs[2].toFloat()); }
        else if (method == "getMaxTranslation") { plhs[0] = MxArray(static_cast<double>(obj->getMaxTranslation())); }
        else if (method == "setMaxRotation") { obj->setMaxRotation(rhs[2].toFloat()); }
        else if (method == "getMaxRotation") { plhs[0] = MxArray(static_cast<double>(obj->getMaxRotation())); }
        else if (method == "setMinGradientMagnitude") { obj->setMinGradientMagnitude(rhs[2].toFloat()); }
        else if (method == "getMinGradientMagnitude") { plhs[0] = MxArray(static_cast<double>(obj->getMinGradientMagnitude())); }
        else if (method == "setMinGradientMagnitudes") { Mat v(rhs[2].toMat()); obj->setMinGradientMagnitudes(v); }
        else if (method == "getMinGradientMagnitudes") { Mat v; obj->getMinGradientMagnitudes(v); plhs[0] = MxArray(v); }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 1) {
        Ptr<OdometryFrame> obj = frames_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
        if (false) {}
        else if (method == "getImage") { Mat v; obj->getImage(v); plhs[0] = MxArray(v); }
        else if (method == "getGrayImage") { Mat v; obj->getGrayImage(v); plhs[0] = MxArray(v); }
        else if (method == "getDepth") { Mat v; obj->getDepth(v); plhs[0] = MxArray(v); }
        else if (method == "getProcessedDepth") { Mat v; obj->getProcessedDepth(v); plhs[0] = MxArray(v); }
        else if (method == "getMask") { Mat v; obj->getMask(v); plhs[0] = MxArray(v); }
        else if (method == "getNormals") { Mat v; obj->getNormals(v); plhs[0] = MxArray(v); }
        else if (method == "getPyramidLevels") { plhs[0] = MxArray(static_cast<double>(obj->getPyramidLevels())); }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 2) {
        Ptr<Odometry> obj = odom_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
        if (method == "computeFrames") {
            nargchk(nrhs==4 && nlhs<=1);
            Ptr<OdometryFrame> s = frames_[rhs[2].toInt()];
            Ptr<OdometryFrame> d = frames_[rhs[3].toInt()];
            Mat Rt;
            obj->compute(*s, *d, Rt);
            plhs[0] = MxArray(Rt);
        }
        else if (method == "compute") {
            nargchk(nrhs>=4 && nlhs<=1);
            if (nrhs == 4) {
                Mat src(rhs[2].toMat()), dst(rhs[3].toMat()), Rt;
                obj->compute(src, dst, Rt);
                plhs[0] = MxArray(Rt);
            }
            else {
                nargchk(nrhs==6);
                Mat srcDepth(rhs[2].toMat()), srcRGB(rhs[3].toMat());
                Mat dstDepth(rhs[4].toMat()), dstRGB(rhs[5].toMat()), Rt;
                obj->compute(srcDepth, srcRGB, dstDepth, dstRGB, Rt);
                plhs[0] = MxArray(Rt);
            }
        }
        else if (method == "prepareFrame") {
            nargchk(nrhs==3 && nlhs==0);
            Ptr<OdometryFrame> f = frames_[rhs[2].toInt()];
            obj->prepareFrame(*f);
        }
        else if (method == "prepareFrames") {
            nargchk(nrhs==4 && nlhs==0);
            Ptr<OdometryFrame> s = frames_[rhs[2].toInt()];
            Ptr<OdometryFrame> d = frames_[rhs[3].toInt()];
            obj->prepareFrames(*s, *d);
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
}
