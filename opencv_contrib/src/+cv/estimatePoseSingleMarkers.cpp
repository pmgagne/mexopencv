/**
 * @file estimatePoseSingleMarkers.cpp
 * @brief mex interface for single marker pose estimation
 * @ingroup aruco
 * @author Amro
 * @date 2016
 *
 * OpenCV 5 removed cv::aruco::estimatePoseSingleMarkers; this wrapper
 * reimplements it with solvePnP on the marker's four canonical corners.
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
    nargchk(nrhs==4 && nlhs<=3);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Process
    vector<vector<Point2f> > corners(MxArrayToVectorVectorPoint<float>(rhs[0]));
    float markerLength = rhs[1].toFloat();
    Mat cameraMatrix(rhs[2].toMat(CV_64F)),
        distCoeffs(rhs[3].toMat(CV_64F));

    // Object points of a marker in its own coordinate system, centered on the
    // marker with Z perpendicular to the marker plane
    vector<Point3f> markerObjPoints;
    float half = markerLength / 2.0f;
    markerObjPoints.push_back(Point3f(-half,  half, 0));
    markerObjPoints.push_back(Point3f( half,  half, 0));
    markerObjPoints.push_back(Point3f( half, -half, 0));
    markerObjPoints.push_back(Point3f(-half, -half, 0));

    vector<Vec3d> rvecs, tvecs;
    for (size_t i=0; i<corners.size(); ++i) {
        Vec3d rvec, tvec;
        solvePnP(markerObjPoints, corners[i], cameraMatrix, distCoeffs,
            rvec, tvec);
        rvecs.push_back(rvec);
        tvecs.push_back(tvec);
    }
    plhs[0] = MxArray(rvecs);
    if (nlhs > 1)
        plhs[1] = MxArray(tvecs);
    if (nlhs > 2)
        plhs[2] = MxArray(markerObjPoints);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
