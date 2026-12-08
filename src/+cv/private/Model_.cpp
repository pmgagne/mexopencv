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
    // TextRecognitionModel methods
    else if (method == "setDecodeType") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextRecognitionModel>(obj)->setDecodeType(
            rhs[2].toString());
    }
    else if (method == "getDecodeType") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextRecognitionModel>(obj)->getDecodeType());
    }
    else if (method == "setDecodeOptsCTCPrefixBeamSearch") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs==0);
        int beamSize = rhs[2].toInt();
        int vocPruneSize = (nrhs > 3) ? rhs[3].toInt() : 0;
        static_pointer_cast<TextRecognitionModel>(obj)->
            setDecodeOptsCTCPrefixBeamSearch(beamSize, vocPruneSize);
    }
    else if (method == "setVocabulary") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextRecognitionModel>(obj)->setVocabulary(
            rhs[2].toVector<string>());
    }
    else if (method == "getVocabulary") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextRecognitionModel>(obj)->getVocabulary());
    }
    else if (method == "recognize") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        Ptr<TextRecognitionModel> m = static_pointer_cast<TextRecognitionModel>(obj);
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
    else if (method == "detect") {
        nargchk(nrhs==3 && nlhs<=2);
        Ptr<TextDetectionModel> m = static_pointer_cast<TextDetectionModel>(obj);
        Mat frame(rhs[2].toMat(CV_32F));
        vector<vector<Point> > detections;
        vector<float> confidences;
        if (nlhs > 1)
            m->detect(frame, detections, confidences);
        else
            m->detect(frame, detections);
        vector<MxArray> arr;
        arr.reserve(detections.size());
        for (size_t i=0; i<detections.size(); ++i)
            arr.push_back(MxArray(vectorToMat(detections[i])));
        plhs[0] = MxArray(arr);
        if (nlhs > 1)
            plhs[1] = MxArray(confidences);
    }
    else if (method == "detectTextRectangles") {
        nargchk(nrhs==3 && nlhs<=2);
        Ptr<TextDetectionModel> m = static_pointer_cast<TextDetectionModel>(obj);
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
        static_pointer_cast<TextDetectionModel_EAST>(obj)->setConfidenceThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getConfidenceThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextDetectionModel_EAST>(obj)->getConfidenceThreshold());
    }
    else if (method == "setNMSThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextDetectionModel_EAST>(obj)->setNMSThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getNMSThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextDetectionModel_EAST>(obj)->getNMSThreshold());
    }
    // TextDetectionModel_DB methods
    else if (method == "setBinaryThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextDetectionModel_DB>(obj)->setBinaryThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getBinaryThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextDetectionModel_DB>(obj)->getBinaryThreshold());
    }
    else if (method == "setPolygonThreshold") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextDetectionModel_DB>(obj)->setPolygonThreshold(
            rhs[2].toFloat());
    }
    else if (method == "getPolygonThreshold") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextDetectionModel_DB>(obj)->getPolygonThreshold());
    }
    else if (method == "setUnclipRatio") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextDetectionModel_DB>(obj)->setUnclipRatio(
            rhs[2].toDouble());
    }
    else if (method == "getUnclipRatio") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextDetectionModel_DB>(obj)->getUnclipRatio());
    }
    else if (method == "setMaxCandidates") {
        nargchk(nrhs==3 && nlhs==0);
        static_pointer_cast<TextDetectionModel_DB>(obj)->setMaxCandidates(
            rhs[2].toInt());
    }
    else if (method == "getMaxCandidates") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(
            static_pointer_cast<TextDetectionModel_DB>(obj)->getMaxCandidates());
    }
    // shared cv::dnn::Model methods
    else if (mexopencv::dnn::modelMethod(*obj, method, nlhs, plhs, nrhs, prhs))
        return;
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
