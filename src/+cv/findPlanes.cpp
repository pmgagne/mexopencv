/**
 * @file findPlanes.cpp
 * @brief mex interface for cv::findPlanes
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && (nrhs%2)==0 && nlhs<=2);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    int block_size = 40;
    int min_size = 40*40;
    double threshold = 0.01;
    double sensor_error_a = 0, sensor_error_b = 0, sensor_error_c = 0;
    for (int i=2; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "BlockSize") block_size = rhs[i+1].toInt();
        else if (key == "MinSize") min_size = rhs[i+1].toInt();
        else if (key == "Threshold") threshold = rhs[i+1].toDouble();
        else if (key == "SensorErrorA") sensor_error_a = rhs[i+1].toDouble();
        else if (key == "SensorErrorB") sensor_error_b = rhs[i+1].toDouble();
        else if (key == "SensorErrorC") sensor_error_c = rhs[i+1].toDouble();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    Mat points3d(rhs[0].toMat(CV_32F));
    Mat normals;
    if (!rhs[1].isEmpty()) normals = rhs[1].toMat(CV_32F);
    Mat mask, plane_coefficients;
    findPlanes(points3d, normals, mask, plane_coefficients,
        block_size, min_size, threshold,
        sensor_error_a, sensor_error_b, sensor_error_c);
    plhs[0] = MxArray(mask);
    if (nlhs > 1) plhs[1] = MxArray(plane_coefficients);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
