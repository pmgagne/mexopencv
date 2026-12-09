/**
 * @file drawAxis.cpp
 * @brief mex interface for drawing a coordinate frame (OpenCV 5 removed
 *   cv::aruco::drawAxis; reimplemented here with projectPoints)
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
    nargchk(nrhs==6 && nlhs<=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    // Process
    Mat image(rhs[0].toMat()),
        cameraMatrix(rhs[1].toMat(CV_64F)),
        distCoeffs(rhs[2].toMat(CV_64F)),
        rvec(rhs[3].toMat(CV_64F)),
        tvec(rhs[4].toMat(CV_64F));
    float length = rhs[5].toFloat();

    // Project the axis endpoints and draw the three lines
    vector<Point3f> axisPoints;
    axisPoints.push_back(Point3f(0, 0, 0));
    axisPoints.push_back(Point3f(length, 0, 0));
    axisPoints.push_back(Point3f(0, length, 0));
    axisPoints.push_back(Point3f(0, 0, length));
    vector<Point2f> imagePoints;
    projectPoints(axisPoints, rvec, tvec, cameraMatrix, distCoeffs, imagePoints);
    line(image, imagePoints[0], imagePoints[1], Scalar(0, 0, 255), 3);    // X red
    line(image, imagePoints[0], imagePoints[2], Scalar(0, 255, 0), 3);    // Y green
    line(image, imagePoints[0], imagePoints[3], Scalar(255, 0, 0), 3);    // Z blue

    plhs[0] = MxArray(image);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
