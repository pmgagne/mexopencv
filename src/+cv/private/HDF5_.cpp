/**
 * @file HDF5_.cpp
 * @brief mex interface for cv::hdf::HDF5
 * @ingroup hdf
 */
#include "mexopencv.hpp"
#include "opencv2/hdf/hdf5.hpp"
using namespace std;
using namespace cv;

// Persistent objects
namespace {
int last_id = 0;
map<int,Ptr<hdf::HDF5> > obj_;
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
        nargchk(nrhs==3 && nlhs<=1);
        obj_[++last_id] = hdf::open(rhs[2].toString());
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    Ptr<hdf::HDF5> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
    }
    else if (method == "close") {
        nargchk(nrhs==2 && nlhs==0);
        obj->close();
    }
    else if (method == "grcreate") {
        nargchk(nrhs==3 && nlhs==0);
        obj->grcreate(rhs[2].toString());
    }
    else if (method == "hlexists") {
        nargchk(nrhs==3 && nlhs<=1);
        plhs[0] = MxArray(obj->hlexists(rhs[2].toString()));
    }
    else if (method == "atwrite") {
        nargchk(nrhs==4 && nlhs==0);
        string label(rhs[3].toString());
        if (rhs[2].isChar())
            obj->atwrite(rhs[2].toString(), label);
        else if (rhs[2].numel() == 1 && rhs[2].isFloat())
            obj->atwrite(rhs[2].toDouble(), label);
        else if (rhs[2].numel() == 1)
            obj->atwrite(rhs[2].toInt(), label);
        else
            obj->atwrite(rhs[2].toMat(), label);
    }
    else if (method == "atread") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat value;
        obj->atread(value, rhs[2].toString());
        plhs[0] = MxArray(value);
    }
    else if (method == "dscreate") {
        nargchk(nrhs>=4 && nrhs<=6 && nlhs==0);
        int rows = rhs[2].toInt();
        int cols = rhs[3].toInt();
        int type = ClassNameMap[rhs[4].toString()];
        string label(rhs[5].toString());
        obj->dscreate(rows, cols, type, label);
    }
    else if (method == "dswrite") {
        nargchk(nrhs==4 && nlhs==0);
        obj->dswrite(rhs[2].toMat(), rhs[3].toString());
    }
    else if (method == "dsread") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat arr;
        obj->dsread(arr, rhs[2].toString());
        plhs[0] = MxArray(arr);
    }
    else if (method == "dsgetsize") {
        nargchk(nrhs==3 && nlhs<=1);
        vector<int> sz(obj->dsgetsize(rhs[2].toString()));
        plhs[0] = MxArray(sz);
    }
    else if (method == "dsgettype") {
        nargchk(nrhs==3 && nlhs<=1);
        plhs[0] = MxArray(obj->dsgettype(rhs[2].toString()));
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}