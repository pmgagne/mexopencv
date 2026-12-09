/**
 * @file createOCRHMMTransitionsTable.cpp
 * @brief mex interface for cv::text::createOCRHMMTransitionsTable
 * @ingroup text
 */
#include "mexopencv.hpp"
#include "opencv2/text.hpp"
using namespace std;
using namespace cv;
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs==2 && nlhs<=1);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string vocabulary(rhs[0].toString());
    vector<string> lexicon(rhs[1].toVector<string>());
    Mat table = text::createOCRHMMTransitionsTable(vocabulary, lexicon);
    plhs[0] = MxArray(table);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
