/**
 * @file FaceRecognizerSF_.cpp
 * @brief mex interface for cv::FaceRecognizerSF
 * @ingroup objdetect
 */
#include "mexopencv.hpp"
#include "opencv2/objdetect/face.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
/// Last object id to allocate
int last_id = 0;
/// Object container
map<int,Ptr<FaceRecognizerSF> > obj_;
}

/**
 * Main entry called from Matlab
 */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=1);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs>=3 && nrhs<=6 && nlhs<=1);
        string model(rhs[2].toString());
        string config = (nrhs > 3 && !rhs[3].isEmpty()) ? rhs[3].toString() : string();
        int bi = (nrhs > 4) ? rhs[4].toInt() : 0;
        int ti = (nrhs > 5) ? rhs[5].toInt() : 0;
        obj_[++last_id] = FaceRecognizerSF::create(model, config, bi, ti);
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    Ptr<FaceRecognizerSF> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
    }
    else if (method == "alignCrop") {
        nargchk(nrhs==4 && nlhs<=1);
        Mat src_img(rhs[2].toMat()), face_box(rhs[3].toMat()), aligned_img;
        obj->alignCrop(src_img, face_box, aligned_img);
        plhs[0] = MxArray(aligned_img);
    }
    else if (method == "feature") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat aligned_img(rhs[2].toMat()), face_feature;
        obj->feature(aligned_img, face_feature);
        plhs[0] = MxArray(face_feature);
    }
    else if (method == "match") {
        nargchk(nrhs>=4 && nrhs<=5 && nlhs<=1);
        Mat f1(rhs[2].toMat()), f2(rhs[3].toMat());
        int dt = (nrhs > 4) ? rhs[4].toInt() : 0;
        plhs[0] = MxArray(obj->match(f1, f2,
            static_cast<FaceRecognizerSF::DisType>(dt)));
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}