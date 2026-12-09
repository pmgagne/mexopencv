/**
 * @file FreeType2_.cpp
 * @brief mex interface for cv::freetype::FreeType2
 * @ingroup freetype
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/freetype.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
MxObjectRegistry<freetype::FreeType2> obj_;

// NOTE: cv::freetype::FreeType2Impl::~FreeType2Impl() raises a cv::Assert on
// FT_Done_Face/FT_Done_FreeType in this OpenCV build, and throwing from a
// (noexcept) destructor aborts the process. Keep every instance alive for the
// whole session so the destructor never runs.
vector<Ptr<freetype::FreeType2> >* keepalive_ =
    new vector<Ptr<freetype::FreeType2> >();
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
        nargchk(nrhs==2 && nlhs<=1);
        Ptr<freetype::FreeType2> inst = freetype::createFreeType2();
        keepalive_->push_back(inst);  // never destroyed (see note above)
        int new_id = obj_.add(inst, "FreeType2");
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<freetype::FreeType2> obj = obj_.get(id, "FreeType2");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "FreeType2");
    }
    else if (method == "loadFontData") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs==0);
        int idx = (nrhs > 3) ? rhs[3].toInt() : 0;
        obj->loadFontData(rhs[2].toString(), idx);
    }
    else if (method == "setSplitNumber") {
        nargchk(nrhs==3 && nlhs==0);
        obj->setSplitNumber(rhs[2].toInt());
    }
    else if (method == "putText") {
        nargchk(nrhs>=8 && nrhs<=10 && nlhs<=1);
        Mat img(rhs[2].toMat());
        string text(rhs[3].toString());
        Point org(rhs[4].toPoint());
        int fontHeight = rhs[5].toInt();
        Scalar color(rhs[6].toScalar());
        int thickness = (nrhs > 7) ? rhs[7].toInt() : -1;
        int line_type = (nrhs > 8) ? rhs[8].toInt() : 8;  // LINE_8
        bool bottomLeftOrigin = (nrhs > 9) ? rhs[9].toBool() : false;
        obj->putText(img, text, org, fontHeight, color, thickness, line_type,
            bottomLeftOrigin);
        plhs[0] = MxArray(img);
    }
    else if (method == "getTextSize") {
        nargchk(nrhs>=4 && nrhs<=5 && nlhs<=2);
        int fontHeight = rhs[3].toInt();
        int thickness = (nrhs > 4) ? rhs[4].toInt() : -1;
        int baseLine = 0;
        Size sz = obj->getTextSize(rhs[2].toString(), fontHeight, thickness, &baseLine);
        plhs[0] = MxArray(sz);
        if (nlhs > 1) plhs[1] = MxArray(baseLine);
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
