/**
 * @file detectMarkers.cpp
 * @brief mex interface for cv::aruco::ArucoDetector::detectMarkers
 * @ingroup aruco
 * @author Amro
 * @date 2016
 */
#include "mexopencv.hpp"
#include "mexopencv_aruco.hpp"
#include "opencv2/objdetect.hpp"
using namespace std;
using namespace cv;
using namespace cv::aruco;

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
    nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=3);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    DetectorParameters params;
    for (int i=2; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "DetectorParameters")
            params = MxArrayToDetectorParameters(rhs[i+1]);
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Process
    Mat image(rhs[0].toMat(CV_8U));
    Dictionary dictionary = MxArrayToDictionary(rhs[1]);
    ArucoDetector detector(dictionary, params);
    vector<vector<Point2f> > corners, rejectedImgPoints;
    vector<int> ids;
    detector.detectMarkers(image, corners, ids,
        (nlhs==3) ? rejectedImgPoints : noArray());
    plhs[0] = MxArray(corners);
    if (nlhs > 1)
        plhs[1] = MxArray(ids);
    if (nlhs > 2)
        plhs[2] = MxArray(rejectedImgPoints);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
