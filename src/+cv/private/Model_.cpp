/**
 * @file Model_.cpp
 * @brief mex interface for the cv::dnn::Model family
 * @ingroup dnn
 *
 * All high-level DNN models (Model, ClassificationModel, DetectionModel,
 * SegmentationModel, KeypointsModel) are stored in a single object map keyed
 * by id; the methods inherited from cv::dnn::Model are shared through
 * mexopencv::dnn::modelMethod.
 */
#include "mexopencv.hpp"
#include "mexopencv_dnn.hpp"
#include <opencv2/dnn.hpp>
using namespace std;
using namespace cv;
using namespace cv::dnn;

// Persistent objects
namespace {
/// Last object id to allocate
int last_id = 0;
/// Object container
map<int,Ptr<Model> > obj_;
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
    nargchk(nrhs>=2 && nlhs<=2);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // Constructor is called. Create a new object from argument
    if (method == "new") {
        nargchk(nrhs>=3 && nrhs<=5 && nlhs<=1);
        string type(rhs[2].toString());
        Ptr<Model> obj;
        if (type == "Model") {
            if (nrhs == 3)
                obj = makePtr<Model>();
            else if (nrhs == 4)
                obj = makePtr<Model>(rhs[3].toString());
            else
                obj = makePtr<Model>(rhs[3].toString(), rhs[4].toString());
        }
        else if (type == "ClassificationModel") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<ClassificationModel>(rhs[3].toString()) :
                makePtr<ClassificationModel>(rhs[3].toString(), rhs[4].toString());
        }
        else if (type == "DetectionModel") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<DetectionModel>(rhs[3].toString()) :
                makePtr<DetectionModel>(rhs[3].toString(), rhs[4].toString());
        }
        else if (type == "SegmentationModel") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<SegmentationModel>(rhs[3].toString()) :
                makePtr<SegmentationModel>(rhs[3].toString(), rhs[4].toString());
        }
        else if (type == "KeypointsModel") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<KeypointsModel>(rhs[3].toString()) :
                makePtr<KeypointsModel>(rhs[3].toString(), rhs[4].toString());
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized model type %s", type.c_str());
        obj_[++last_id] = obj;
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    // Big operation switch
    Ptr<Model> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
        return;
    }

    // ClassificationModel methods
    if (method == "classify") {
        nargchk(nrhs==3 && nlhs<=2);
        Ptr<ClassificationModel> m =
            static_pointer_cast<ClassificationModel>(obj);
        Mat frame(rhs[2].toMat(CV_32F));
        int classId = -1;
        float conf = 0.0f;
        m->classify(frame, classId, conf);
        plhs[0] = MxArray(classId);
        if (nlhs > 1)
            plhs[1] = MxArray(conf);
    }
    else if (method == "setEnableSoftmaxPostProcessing") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<ClassificationModel>(obj)->setEnableSoftmaxPostProcessing(
            rhs[2].toBool());
    }
    else if (method == "getEnableSoftmaxPostProcessing") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<ClassificationModel>(obj)->getEnableSoftmaxPostProcessing());
    }
    // DetectionModel methods
    else if (method == "detect") {
        nargchk(nrhs>=3 && nrhs<=7 && nlhs<=3);
        Ptr<DetectionModel> m = static_pointer_cast<DetectionModel>(obj);
        Mat frame(rhs[2].toMat(CV_32F));
        float confThreshold = 0.5f;
        float nmsThreshold = 0.0f;
        if (nrhs > 3) confThreshold = rhs[3].toFloat();
        if (nrhs > 4) nmsThreshold = rhs[4].toFloat();
        vector<int> classIds;
        vector<float> confidences;
        vector<Rect> boxes;
        m->detect(frame, classIds, confidences, boxes, confThreshold, nmsThreshold);
        plhs[0] = MxArray(classIds);
        if (nlhs > 1)
            plhs[1] = MxArray(confidences);
        if (nlhs > 2)
            plhs[2] = MxArray(vectorToMat(boxes));
    }
    else if (method == "setNmsAcrossClasses") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<DetectionModel>(obj)->setNmsAcrossClasses(
            rhs[2].toBool());
    }
    else if (method == "getNmsAcrossClasses") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<DetectionModel>(obj)->getNmsAcrossClasses());
    }
    // SegmentationModel methods
    else if (method == "segment") {
        nargchk(nrhs==3 && nlhs<=1);
        Ptr<SegmentationModel> m = static_pointer_cast<SegmentationModel>(obj);
        Mat frame(rhs[2].toMat(CV_32F));
        Mat mask;
        m->segment(frame, mask);
        plhs[0] = MxArray(mask);
    }
    // KeypointsModel methods
    else if (method == "estimate") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        Ptr<KeypointsModel> m = static_pointer_cast<KeypointsModel>(obj);
        Mat frame(rhs[2].toMat(CV_32F));
        float thresh = (nrhs > 3) ? rhs[3].toFloat() : 0.5f;
        vector<Point2f> points(m->estimate(frame, thresh));
        plhs[0] = MxArray(points);
    }
    // shared cv::dnn::Model methods
    else if (mexopencv::dnn::modelMethod(*obj, method, nlhs, plhs, nrhs, prhs))
        return;
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
