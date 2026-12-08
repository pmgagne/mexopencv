/**
 * @file Tokenizer_.cpp
 * @brief mex interface for cv::dnn::Tokenizer
 * @ingroup dnn
 */
#include "mexopencv.hpp"
#include "opencv2/dnn.hpp"
using namespace std;
using namespace cv;
using namespace cv::dnn;

// Persistent objects
namespace {
/// Last object id to allocate
int last_id = 0;
/// Object container
map<int,Ptr<Tokenizer> > obj_;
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
    nargchk(nrhs>=2 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // Constructor is called. Create a new object from argument
    if (method == "new") {
        nargchk(nrhs<=3 && nlhs<=1);
        if (nrhs == 3)
            obj_[++last_id] = makePtr<Tokenizer>(
                Tokenizer::load(rhs[2].toString()));
        else
            obj_[++last_id] = makePtr<Tokenizer>();
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    // Big operation switch
    Ptr<Tokenizer> obj = obj_[id];
    if (obj.empty())
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id);
        mexUnlock();
    }
    else if (method == "load") {
        nargchk(nrhs==3 && nlhs<=1);
        obj_[id] = makePtr<Tokenizer>(Tokenizer::load(rhs[2].toString()));
    }
    else if (method == "encode") {
        nargchk(nrhs==3 && nlhs<=1);
        vector<int> ids;
        if (rhs[2].isCell())
            ids = obj->encode(rhs[2].toVector<string>());
        else
            ids = obj->encode(rhs[2].toString());
        plhs[0] = MxArray(ids);
    }
    else if (method == "decode") {
        nargchk(nrhs==3 && nlhs<=1);
        vector<int> tokens(rhs[2].toVector<int>());
        plhs[0] = MxArray(obj->decode(tokens));
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}
