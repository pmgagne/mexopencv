/**
 * @file HistogramPhaseUnwrapping_.cpp
 * @brief mex interface for cv::phase_unwrapping::HistogramPhaseUnwrapping
 * @ingroup phase_unwrapping
 */
#include "mexopencv.hpp"
#include "opencv2/phase_unwrapping.hpp"
using namespace std;
using namespace cv;
using namespace cv::phase_unwrapping;

// Persistent objects
namespace {
/// Last object id to allocate
int last_id = 0;
/// Object container
map<int,Ptr<HistogramPhaseUnwrapping> > obj_;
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
        nargchk(nrhs<=3 && nlhs<=1);
        HistogramPhaseUnwrapping::Params p;
        if (nrhs > 2 && rhs[2].isStruct() && rhs[2].numel()==1) {
            MxArray s(rhs[2]);
            if (s.isField("width")) p.width = s.at("width").toInt();
            if (s.isField("height")) p.height = s.at("height").toInt();
            if (s.isField("histThresh")) p.histThresh = s.at("histThresh").toFloat();
            if (s.isField("nbrOfSmallBins")) p.nbrOfSmallBins = s.at("nbrOfSmallBins").toInt();
            if (s.isField("nbrOfLargeBins")) p.nbrOfLargeBins = s.at("nbrOfLargeBins").toInt();
        }
        obj_[++last_id] = HistogramPhaseUnwrapping::create(p);
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    Ptr<HistogramPhaseUnwrapping> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
    }
    else if (method == "unwrapPhaseMap") {
        nargchk(nrhs>=3 && nrhs<=4 && nlhs<=1);
        Mat wrappedPhaseMap(rhs[2].toMat(CV_32F)), unwrappedPhaseMap, shadowMask;
        if (nrhs > 3 && !rhs[3].isEmpty()) shadowMask = rhs[3].toMat();
        obj->unwrapPhaseMap(wrappedPhaseMap, unwrappedPhaseMap, shadowMask);
        plhs[0] = MxArray(unwrappedPhaseMap);
    }
    else if (method == "getInverseReliabilityMap") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat reliabilityMap;
        obj->getInverseReliabilityMap(reliabilityMap);
        plhs[0] = MxArray(reliabilityMap);
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
