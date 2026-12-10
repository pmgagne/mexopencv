/**
 * @file estimatePoseCharucoBoard.cpp
 * @brief mex interface for charuco board pose estimation
 * @ingroup aruco
 * @author Amro
 * @date 2016
 *
 * OpenCV 5 removed cv::aruco::estimatePoseCharucoBoard; this wrapper
 * reimplements it using Board::matchImagePoints followed by solvePnP.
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
    nargchk(nrhs>=5 && (nrhs%2)==1 && nlhs<=3);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Option processing
    Mat rvec, tvec;
    bool useExtrinsicGuess = false;
    for (int i=5; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Rvec")
            rvec = rhs[i+1].toMat(CV_64F);
        else if (key == "Tvec")
            tvec = rhs[i+1].toMat(CV_64F);
        else if (key == "UseExtrinsicGuess")
            useExtrinsicGuess = rhs[i+1].toBool();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    if (!rvec.empty() && !tvec.empty())
        useExtrinsicGuess = true;

    // Process
    vector<Point2f> charucoCorners(rhs[0].toVector<Point2f>());
    vector<int> charucoIds(rhs[1].toVector<int>());
    CharucoBoard board = MxArrayToCharucoBoard(rhs[2]);
    Mat cameraMatrix(rhs[3].toMat(CV_64F)),
        distCoeffs(rhs[4].toMat(CV_64F));

    vector<Point3f> objPoints;
    vector<Point2f> imgPoints;
    board.matchImagePoints(charucoCorners, charucoIds, objPoints, imgPoints);
    bool valid = !objPoints.empty();
    if (valid)
        valid = solvePnP(objPoints, imgPoints, cameraMatrix, distCoeffs,
            rvec, tvec, useExtrinsicGuess, SOLVEPNP_ITERATIVE);
    else {
        rvec = Mat::zeros(3, 1, CV_64F);
        tvec = Mat::zeros(3, 1, CV_64F);
    }
    plhs[0] = MxArray(rvec);
    if (nlhs > 1)
        plhs[1] = MxArray(tvec);
    if (nlhs > 2)
        plhs[2] = MxArray(valid);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
