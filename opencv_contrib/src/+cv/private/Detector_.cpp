/**
 * @file Detector_.cpp
 * @brief mex interface for cv::linemod::Detector
 * @ingroup rgbd
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "mexopencv_rgbd.hpp"
#include "opencv2/rgbd/linemod.hpp"
using namespace std;
using namespace cv;
using namespace cv::linemod;

// Persistent objects
namespace {
MxObjectRegistry<Detector> obj_;

/** Convert vector<Match> to struct array
 * @param matches vector of template matches
 * @return struct-array MxArray object
 */
MxArray toStruct(const vector<Match>& matches)
{
    const char *fields[] = {"x", "y", "similarity", "class_id", "template_id"};
    MxArray s = MxArray::Struct(fields, 5, 1, matches.size());
    for (mwIndex i = 0; i < matches.size(); ++i) {
        s.set("x", matches[i].x, i);
        s.set("y", matches[i].y, i);
        s.set("similarity", matches[i].similarity, i);
        s.set("class_id", matches[i].class_id, i);
        s.set("template_id", matches[i].template_id, i);
    }
    return s;
}

/** Create a modality from a spec struct
 * @param spec struct with a `type` field and modality-specific parameters
 * @return smart pointer to the created modality
 */
Ptr<Modality> modalityFromSpec(const MxArray& spec)
{
    CV_Assert(spec.isStruct() && spec.numel()==1);
    string type(spec.at("type").toString());
    if (type == "ColorGradient") {
        return ColorGradient::create(
            spec.isField("weak_threshold") ? spec.at("weak_threshold").toFloat() : 10.0f,
            spec.isField("num_features") ? static_cast<size_t>(spec.at("num_features").toInt()) : 30,
            spec.isField("strong_threshold") ? spec.at("strong_threshold").toFloat() : 30.0f);
    }
    else if (type == "DepthNormal") {
        return DepthNormal::create(
            spec.isField("distance_threshold") ? spec.at("distance_threshold").toInt() : 5,
            spec.isField("difference_threshold") ? spec.at("difference_threshold").toInt() : 3,
            spec.isField("num_features") ? static_cast<size_t>(spec.at("num_features").toInt()) : 15,
            spec.isField("extract_threshold") ? spec.at("extract_threshold").toInt() : 10);
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized modality type %s", type.c_str());
    return Ptr<Modality>();
}

/** Convert a cell array of Mats to vector<Mat> */
vector<Mat> toVectorMat(const MxArray& arr)
{
    vector<Mat> v;
    if (arr.isCell()) {
        vector<MxArray> a(arr.toVector<MxArray>());
        v.reserve(a.size());
        for (size_t i = 0; i < a.size(); ++i)
            v.push_back(a[i].toMat());
    }
    else if (!arr.isEmpty())
        v.push_back(arr.toMat());
    return v;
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
        nargchk(nrhs>=2 && nrhs<=4 && nlhs<=1);
        int new_id = 0;
        if (nrhs < 4) {
            new_id = obj_.add(makePtr<Detector>(), "Detector");
        }
        else {
            vector<MxArray> specs(rhs[2].toVector<MxArray>());
            vector<int> T_at_level(rhs[3].toVector<int>());
            vector<Ptr<Modality> > modalities;
            modalities.reserve(specs.size());
            for (size_t i = 0; i < specs.size(); ++i)
                modalities.push_back(modalityFromSpec(specs[i]));
            new_id = obj_.add(makePtr<Detector>(modalities, T_at_level),
                "Detector");
        }
        plhs[0] = MxArray(new_id);
        return;
    }

    // Big operation switch
    Ptr<Detector> obj = obj_.get(id, "Detector");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Detector");
    }
    else if (method == "addTemplate") {
        nargchk(nrhs==5 && nlhs<=2);
        vector<Mat> sources(toVectorMat(rhs[2]));
        string class_id(rhs[3].toString());
        Mat object_mask(rhs[4].toMat());
        Rect boundingBox;
        int template_id = obj->addTemplate(sources, class_id, object_mask,
            &boundingBox);
        plhs[0] = MxArray(template_id);
        if (nlhs > 1)
            plhs[1] = MxArray(boundingBox);
    }
    else if (method == "match") {
        nargchk(nrhs>=4 && nrhs<=5 && nlhs<=2);
        vector<Mat> sources(toVectorMat(rhs[2]));
        float threshold = rhs[3].toFloat();
        vector<string> class_ids;
        if (nrhs > 4)
            class_ids = rhs[4].toVector<string>();
        vector<Match> matches;
        obj->match(sources, threshold, matches, class_ids);
        plhs[0] = toStruct(matches);
    }
    else if (method == "numClasses") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->numClasses());
    }
    else if (method == "numTemplates") {
        nargchk(nrhs>=2 && nrhs<=3 && nlhs<=1);
        if (nrhs == 3)
            plhs[0] = MxArray(obj->numTemplates(rhs[2].toString()));
        else
            plhs[0] = MxArray(obj->numTemplates());
    }
    else if (method == "classIds") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->classIds());
    }
    else if (method == "getT") {
        nargchk(nrhs==3 && nlhs<=1);
        plhs[0] = MxArray(obj->getT(rhs[2].toInt()));
    }
    else if (method == "pyramidLevels") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->pyramidLevels());
    }
    else if (method == "getModalities") {
        nargchk(nrhs==2 && nlhs<=1);
        const vector<Ptr<Modality> >& mods(obj->getModalities());
        vector<string> names;
        names.reserve(mods.size());
        for (size_t i=0; i<mods.size(); ++i)
            names.push_back(mods[i]->name());
        plhs[0] = MxArray(names);
    }
    else if (method == "writeClasses") {
        nargchk(nrhs>=2 && nrhs<=3 && nlhs==0);
        string format = (nrhs > 2) ? rhs[2].toString() : "templates_%s.yml.gz";
        obj->writeClasses(format);
    }
    else if (method == "readClasses") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs==0);
        vector<string> class_ids(rhs[2].toVector<string>());
        string format = (nrhs > 3) ? rhs[3].toString() : "templates_%s.yml.gz";
        obj->readClasses(class_ids, format);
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
