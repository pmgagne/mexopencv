/**
 * @file mexopencv_dnn.hpp
 * @brief Common definitions for the dnn module
 * @ingroup dnn
 *
 * Shared option maps and a dispatcher for the methods that the whole
 * cv::dnn::Model family (Model, ClassificationModel, DetectionModel,
 * SegmentationModel, KeypointsModel) inherits from cv::dnn::Model.
 */
#ifndef MEXOPENCV_DNN_HPP
#define MEXOPENCV_DNN_HPP

#include "mexopencv.hpp"
#include "opencv2/dnn.hpp"

namespace mexopencv {
namespace dnn {

/// Translate a backend name used in mexopencv to cv::dnn::Backend
int toBackend(const std::string& name);

/// Translate a target name used in mexopencv to cv::dnn::Target
int toTarget(const std::string& name);

/**
 * Handle the cv::dnn::Model methods that are shared by every derived model.
 * @param obj     the model object
 * @param method  method name (rhs[1] of the calling MEX)
 * @param nlhs,plhs,nrhs,prhs  pass-through of the calling MEX arguments
 * @return true if `method` was recognized and handled
 */
bool modelMethod(cv::dnn::Model& obj, const std::string& method,
    int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]);

} // namespace dnn
} // namespace mexopencv

#endif
