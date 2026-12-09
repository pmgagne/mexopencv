/**
 * @file blobFromImage.cpp
 * @brief mex interface for cv::dnn::blobFromImage
 * @ingroup dnn
 */
#include "mexopencv.hpp"
#include "opencv2/dnn.hpp"
using namespace std;
using namespace cv;
using namespace cv::dnn;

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
    nargchk(nrhs>=1 && (nrhs%2)==1 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    double scalefactor = 1.0;
    Size size;
    Scalar mean;
    bool swapRB = false;
    bool crop = false;
    int ddepth = CV_32F;
    int interpolation = cv::INTER_LINEAR;
    for (int i=1; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "ScaleFactor")
            scalefactor = rhs[i+1].toDouble();
        else if (key == "Size")
            size = rhs[i+1].toSize();
        else if (key == "Mean")
            mean = rhs[i+1].toScalar();
        else if (key == "SwapRB")
            swapRB = rhs[i+1].toBool();
        else if (key == "Crop")
            crop = rhs[i+1].toBool();
        else if (key == "Depth")
            ddepth = ClassNameMap[rhs[i+1].toString()];
        else if (key == "Interpolation")
            interpolation = InterpType[rhs[i+1].toString()];
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Process
    Mat image(rhs[0].toMat(CV_32F)), blob;
    blobFromImage(image, blob, scalefactor, size, mean, swapRB, crop,
        ddepth, interpolation);
    plhs[0] = MxArray(blob);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
