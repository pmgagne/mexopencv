/**
 * @file detectCharucoDiamond.cpp
 * @brief mex interface for cv::aruco::CharucoDetector::detectDiamonds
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
    nargchk(nrhs>=3 && (nrhs%2)==1 && nlhs<=2);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    Mat cameraMatrix, distCoeffs;
    for (int i=3; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "CameraMatrix")
            cameraMatrix = rhs[i+1].toMat(CV_64F);
        else if (key == "DistCoeffs")
            distCoeffs = rhs[i+1].toMat(CV_64F);
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }

    // Process
    Mat image(rhs[0].toMat(CV_8U));
    vector<vector<Point2f> > markerCorners(MxArrayToVectorVectorPoint<float>(rhs[1]));
    vector<int> markerIds(rhs[2].toVector<int>());
    // detectDiamonds requires a 3x3 board; it only uses the CharucoParameters
    // (camera matrix/dist coeffs), so the board itself is otherwise unused.
    CharucoBoard board(Size(3, 3), 1.0f, 0.5f,
        getPredefinedDictionary(cv::aruco::DICT_4X4_50));
    CharucoParameters charucoParams;
    charucoParams.cameraMatrix = cameraMatrix;
    charucoParams.distCoeffs = distCoeffs;
    CharucoDetector detector(board, charucoParams);
    vector<vector<Point2f> > diamondCorners;
    vector<Vec4i> diamondIds;
    detector.detectDiamonds(image, diamondCorners, diamondIds,
        markerCorners, markerIds);
    plhs[0] = MxArray(diamondCorners);
    if (nlhs > 1)
        plhs[1] = MxArray(diamondIds);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
