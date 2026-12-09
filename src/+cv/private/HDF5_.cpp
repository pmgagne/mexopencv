/**
 * @file HDF5_.cpp
 * @brief mex interface for cv::hdf::HDF5
 * @ingroup hdf
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/hdf/hdf5.hpp"
using namespace std;
using namespace cv;

// Persistent objects (per-MEX registry, one mexLock per live handle)
namespace {
MxObjectRegistry<hdf::HDF5> obj_;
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
        nargchk(nrhs==3 && nlhs==1);
        int new_id = obj_.add(hdf::open(rhs[2].toString()), "HDF5");
        plhs[0] = MxArray(new_id);
        return;
    }

    Ptr<hdf::HDF5> obj = obj_.get(id, "HDF5");
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "HDF5");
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
        // id, method, rows, cols, type, label
        nargchk(nrhs==6 && nlhs==0);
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

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
