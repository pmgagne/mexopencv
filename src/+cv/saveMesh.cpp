/**
 * @file saveMesh.cpp
 * @brief mex interface for cv::saveMesh
 * @ingroup ptcloud
 */
#include "mexopencv.hpp"
#include "opencv2/ptcloud.hpp"
using namespace std;
using namespace cv;

static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=3 && (nrhs%2)==1 && nlhs==0);
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string filename(rhs[0].toString());
    Mat vertices(rhs[1].toMat(CV_32F));
    if (vertices.channels() == 1 && vertices.cols == 3)
        vertices = vertices.reshape(3, 0);
    vector<Mat> indices;
    {
        vector<MxArray> arr(rhs[2].toVector<MxArray>());
        indices.reserve(arr.size());
        for (size_t i=0; i<arr.size(); ++i) {
            vector<int> v(arr[i].toVector<int>());
            Mat m(v, true);  // copy, since `v` does not outlive this iteration
            indices.push_back(m.reshape(1, 1));  // 1xK CV_32S
        }
    }
    Mat normals, colors, texCoords;
    for (int i=3; i<nrhs; i+=2) {
        string key(rhs[i].toString());
        if (key == "Normals")
            normals = rhs[i+1].toMat(CV_32F);
        else if (key == "Colors")
            colors = rhs[i+1].toMat(CV_32F);
        else if (key == "TexCoords")
            texCoords = rhs[i+1].toMat(CV_32F);
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    if (!normals.empty() && normals.channels() == 1 && normals.cols == 3)
        normals = normals.reshape(3, 0);
    if (!colors.empty() && colors.channels() == 1 && colors.cols == 3)
        colors = colors.reshape(3, 0);
    saveMesh(filename, vertices, indices, normals, colors, texCoords);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
