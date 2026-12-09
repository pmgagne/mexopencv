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
#include "MxObjectRegistry.hpp"
#include "mexopencv_dnn.hpp"
#include <opencv2/dnn.hpp>
using namespace std;
using namespace cv;
using namespace cv::dnn;

// Persistent objects
namespace {
enum ModelTypeTag {
    MODEL_TAG = 0,
    CLASSIFICATION_TAG = 1,
    DETECTION_TAG = 2,
    SEGMENTATION_TAG = 3,
    KEYPOINTS_TAG = 4,
    TEXT_RECOGNITION_TAG = 5,
    TEXT_DETECTION_EAST_TAG = 6,
    TEXT_DETECTION_DB_TAG = 7
};

int modelTypeTag(const string& type)
{
    if (type == "Model")                 return MODEL_TAG;
    if (type == "ClassificationModel")   return CLASSIFICATION_TAG;
    if (type == "DetectionModel")        return DETECTION_TAG;
    if (type == "SegmentationModel")     return SEGMENTATION_TAG;
    if (type == "KeypointsModel")        return KEYPOINTS_TAG;
    if (type == "TextRecognitionModel")  return TEXT_RECOGNITION_TAG;
    if (type == "TextDetectionModel_EAST") return TEXT_DETECTION_EAST_TAG;
    if (type == "TextDetectionModel_DB")   return TEXT_DETECTION_DB_TAG;
    mexErrMsgIdAndTxt("mexopencv:error",
        "Unrecognized model type %s", type.c_str());
    return -1;  // unreachable
}

MxMultiObjectRegistry obj_;

/** Checked cast backed by the registry type tag (cv::dnn::Model has no RTTI). */
template <typename T>
Ptr<T> checkedModelCast(const Ptr<Model>& obj, int actualTag, int expectedTag,
    const char *typeName)
{
    if (actualTag != expectedTag)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Model is not a %s", typeName);
    return static_pointer_cast<T>(obj);
}
}

/**
 * Main entry called from Matlab
 * @param nlhs number of left-hand-side arguments
 * @param plhs pointers to mxArrays in the left-hand-side
 * @param nrhs number of right-hand-side arguments
 * @param prhs pointers to mxArrays in the right-hand-side
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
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
        else if (type == "TextRecognitionModel") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<TextRecognitionModel>(rhs[3].toString()) :
                makePtr<TextRecognitionModel>(rhs[3].toString(), rhs[4].toString());
        }
        else if (type == "TextDetectionModel_EAST") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<TextDetectionModel_EAST>(rhs[3].toString()) :
                makePtr<TextDetectionModel_EAST>(rhs[3].toString(), rhs[4].toString());
        }
        else if (type == "TextDetectionModel_DB") {
            nargchk(nrhs>=4);
            obj = (nrhs == 4) ?
                makePtr<TextDetectionModel_DB>(rhs[3].toString()) :
                makePtr<TextDetectionModel_DB>(rhs[3].toString(), rhs[4].toString());
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized model type %s", type.c_str());
        int new_id = obj_.add(modelTypeTag(type), obj, "Model");
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Model");
        return;
    }
    const int type = obj_.typeOf(id);
    if (type < 0)
        mexErrMsgIdAndTxt("mexopencv:error", "Model not found id=%d", id);
    Ptr<Model> obj = obj_.get<Model>(id, type, "Model");

    // ClassificationModel methods
    if (method == "classify") {
        nargchk(nrhs==3 && nlhs<=2);
        Ptr<ClassificationModel> m =
            checkedModelCast<ClassificationModel>(obj, type, CLASSIFICATION_TAG, "ClassificationModel");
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
        checkedModelCast<ClassificationModel>(obj, type, CLASSIFICATION_TAG, "ClassificationModel")->setEnableSoftmaxPostProcessing(
            rhs[2].toBool());
    }
    else if (method == "getEnableSoftmaxPostProcessing") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<ClassificationModel>(obj, type, CLASSIFICATION_TAG, "ClassificationModel")->getEnableSoftmaxPostProcessing());
    }
    // DetectionModel / TextDetectionModel methods (dispatch by real type)
    else if (method == "detect") {
        if (type == TEXT_DETECTION_EAST_TAG || type == TEXT_DETECTION_DB_TAG) {
            Ptr<TextDetectionModel> tm =
                static_pointer_cast<TextDetectionModel>(obj);
            nargchk(nrhs==3 && nlhs>=1 && nlhs<=2);
            Mat frame(rhs[2].toMat(CV_32F));
            vector<vector<Point> > detections;
            vector<float> confidences;
            if (nlhs > 1)
                tm->detect(frame, detections, confidences);
            else
                tm->detect(frame, detections);
            vector<MxArray> arr;
            arr.reserve(detections.size());
            for (size_t i=0; i<detections.size(); ++i)
                arr.push_back(MxArray(vectorToMat(detections[i])));
            plhs[0] = MxArray(arr);
            if (nlhs > 1)
                plhs[1] = MxArray(confidences);
        }
        else if (type == DETECTION_TAG) {
            Ptr<DetectionModel> m =
                static_pointer_cast<DetectionModel>(obj);
            nargchk(nrhs>=3 && nrhs<=5 && nlhs>=1 && nlhs<=3);
            Mat frame(rhs[2].toMat(CV_32F));
            float confThreshold = 0.5f;
            float nmsThreshold = 0.0f;
            if (nrhs > 3) confThreshold = rhs[3].toFloat();
            if (nrhs > 4) nmsThreshold = rhs[4].toFloat();
            vector<int> classIds;
            vector<float> confidences;
            vector<Rect> boxes;
            m->detect(frame, classIds, confidences, boxes,
                confThreshold, nmsThreshold);
            plhs[0] = MxArray(classIds);
            if (nlhs > 1)
                plhs[1] = MxArray(confidences);
            if (nlhs > 2)
                plhs[2] = MxArray(vectorToMat(boxes));
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Model is not a DetectionModel or TextDetectionModel");
    }
    else if (method == "setNmsAcrossClasses") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<DetectionModel>(obj, type, DETECTION_TAG, "DetectionModel")->setNmsAcrossClasses(
            rhs[2].toBool());
    }
    else if (method == "getNmsAcrossClasses") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<DetectionModel>(obj, type, DETECTION_TAG, "DetectionModel")->getNmsAcrossClasses());
    }
    // SegmentationModel methods
    else if (method == "segment") {
        nargchk(nrhs==3 && nlhs<=1);
        Ptr<SegmentationModel> m = checkedModelCast<SegmentationModel>(obj, type, SEGMENTATION_TAG, "SegmentationModel");
        Mat frame(rhs[2].toMat(CV_32F));
        Mat mask;
        m->segment(frame, mask);
        plhs[0] = MxArray(mask);
    }
    // KeypointsModel methods
    else if (method == "estimate") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        Ptr<KeypointsModel> m = checkedModelCast<KeypointsModel>(obj, type, KEYPOINTS_TAG, "KeypointsModel");
        Mat frame(rhs[2].toMat(CV_32F));
        float thresh = (nrhs > 3) ? rhs[3].toFloat() : 0.5f;
        vector<Point2f> points(m->estimate(frame, thresh));
        plhs[0] = MxArray(points);
    }
    // TextRecognitionModel methods
    else if (method == "setDecodeType") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextRecognitionModel>(obj, type, TEXT_RECOGNITION_TAG, "TextRecognitionModel")->setDecodeType(
            rhs[2].toString());
    }
    else if (method == "getDecodeType") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextRecognitionModel>(obj, type, TEXT_RECOGNITION_TAG, "TextRecognitionModel")->getDecodeType());
    }
    else if (method == "setDecodeOptsCTCPrefixBeamSearch") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs==0);
        int beamSize = rhs[2].toInt();
        int vocPruneSize = (nrhs > 3) ? rhs[3].toInt() : 0;
        checkedModelCast<TextRecognitionModel>(obj, type, TEXT_RECOGNITION_TAG, "TextRecognitionModel")->
            setDecodeOptsCTCPrefixBeamSearch(beamSize, vocPruneSize);
    }
    else if (method == "setVocabulary") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextRecognitionModel>(obj, type, TEXT_RECOGNITION_TAG, "TextRecognitionModel")->setVocabulary(
            rhs[2].toVector<string>());
    }
    else if (method == "getVocabulary") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextRecognitionModel>(obj, type, TEXT_RECOGNITION_TAG, "TextRecognitionModel")->getVocabulary());
    }
    else if (method == "recognize") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        Ptr<TextRecognitionModel> m = checkedModelCast<TextRecognitionModel>(obj, type, TEXT_RECOGNITION_TAG, "TextRecognitionModel");
        Mat frame(rhs[2].toMat(CV_32F));
        if (nrhs == 3) {
            string res = m->recognize(frame);
            plhs[0] = MxArray(res);
        }
        else {
            vector<Rect> roiRects(rhs[3].toVector<Rect>());
            vector<string> results;
            m->recognize(frame, roiRects, results);
            plhs[0] = MxArray(results);
        }
    }
    // TextDetectionModel methods
    else if (method == "detectTextRectangles") {
        nargchk(nrhs==3 && nlhs<=2);
        if (type != TEXT_DETECTION_EAST_TAG && type != TEXT_DETECTION_DB_TAG)
            mexErrMsgIdAndTxt("mexopencv:error",
                "Model is not a TextDetectionModel");
        Ptr<TextDetectionModel> m =
            static_pointer_cast<TextDetectionModel>(obj);
        Mat frame(rhs[2].toMat(CV_32F));
        vector<RotatedRect> detections;
        vector<float> confidences;
        if (nlhs > 1)
            m->detectTextRectangles(frame, detections, confidences);
        else
            m->detectTextRectangles(frame, detections);
        plhs[0] = MxArray(detections);
        if (nlhs > 1)
            plhs[1] = MxArray(confidences);
    }
    // TextDetectionModel_EAST methods
    else if (method == "setConfidenceThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextDetectionModel_EAST>(obj, type, TEXT_DETECTION_EAST_TAG, "TextDetectionModel_EAST")->setConfidenceThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getConfidenceThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextDetectionModel_EAST>(obj, type, TEXT_DETECTION_EAST_TAG, "TextDetectionModel_EAST")->getConfidenceThreshold());
    }
    else if (method == "setNMSThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextDetectionModel_EAST>(obj, type, TEXT_DETECTION_EAST_TAG, "TextDetectionModel_EAST")->setNMSThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getNMSThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextDetectionModel_EAST>(obj, type, TEXT_DETECTION_EAST_TAG, "TextDetectionModel_EAST")->getNMSThreshold());
    }
    // TextDetectionModel_DB methods
    else if (method == "setBinaryThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->setBinaryThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getBinaryThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->getBinaryThreshold());
    }
    else if (method == "setPolygonThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->setPolygonThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getPolygonThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->getPolygonThreshold());
    }
    else if (method == "setUnclipRatio") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->setUnclipRatio(
            rhs[2].toDouble());
    }
    else if (method == "getUnclipRatio") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->getUnclipRatio());
    }
    else if (method == "setMaxCandidates") {
        nargchk(nrhs==3 && nlhs==0);
        checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->setMaxCandidates(
            rhs[2].toInt());
    }
    else if (method == "getMaxCandidates") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            checkedModelCast<TextDetectionModel_DB>(obj, type, TEXT_DETECTION_DB_TAG, "TextDetectionModel_DB")->getMaxCandidates());
    }
    // shared cv::dnn::Model methods
    else if (mexopencv::dnn::modelMethod(*obj, method, nlhs, plhs, nrhs, prhs))
        return;
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
