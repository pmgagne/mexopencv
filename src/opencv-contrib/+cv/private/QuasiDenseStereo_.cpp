/**
 * @file QuasiDenseStereo_.cpp
 * @brief mex interface for cv::stereo::QuasiDenseStereo
 * @ingroup xstereo
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/xstereo.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
MxObjectRegistry<stereo::QuasiDenseStereo> obj_;

/** Convert vector<MatchQuasiDense> to struct array */
MxArray toStruct(const vector<stereo::MatchQuasiDense>& matches)
{
    const char *fields[] = {"p0", "p1", "corr"};
    MxArray s = MxArray::Struct(fields, 3, 1, matches.size());
    for (mwIndex i = 0; i < matches.size(); ++i) {
        s.set("p0", matches[i].p0, i);
        s.set("p1", matches[i].p1, i);
        s.set("corr", matches[i].corr, i);
    }
    return s;
}
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=1);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    if (method == "new") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        Size monoImgSize(rhs[2].toSize());
        string paramFilepath = (nrhs > 3) ? rhs[3].toString() : string();
        int new_id = obj_.add(stereo::QuasiDenseStereo::create(monoImgSize, paramFilepath), "stereo::QuasiDenseStereo");
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<stereo::QuasiDenseStereo> obj = obj_.get(id, "stereo::QuasiDenseStereo");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "stereo::QuasiDenseStereo");
    }
    else if (method == "loadParameters") {
        nargchk(nrhs==3 && nlhs==0);
        obj->loadParameters(rhs[2].toString());
    }
    else if (method == "saveParameters") {
        nargchk(nrhs==3 && nlhs==0);
        obj->saveParameters(rhs[2].toString());
    }
    else if (method == "getSparseMatches") {
        nargchk(nrhs==2 && nlhs<=1);
        vector<stereo::MatchQuasiDense> matches;
        obj->getSparseMatches(matches);
        plhs[0] = toStruct(matches);
    }
    else if (method == "getDenseMatches") {
        nargchk(nrhs==2 && nlhs<=1);
        vector<stereo::MatchQuasiDense> matches;
        obj->getDenseMatches(matches);
        plhs[0] = toStruct(matches);
    }
    else if (method == "process") {
        nargchk(nrhs==4 && nlhs==0);
        Mat imgLeft(rhs[2].toMat()), imgRight(rhs[3].toMat());
        obj->process(imgLeft, imgRight);
    }
    else if (method == "getMatch") {
        nargchk(nrhs==4 && nlhs<=1);
        Point2f p = obj->getMatch(rhs[2].toInt(), rhs[3].toInt());
        plhs[0] = MxArray(p);
    }
    else if (method == "getDisparity") {
        nargchk(nrhs==2 && nlhs<=1);
        plhs[0] = MxArray(obj->getDisparity());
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
