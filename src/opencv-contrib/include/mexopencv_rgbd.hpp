/**
 * @file mexopencv_rgbd.hpp
 * @brief Common definitions for the rgbd module
 * @ingroup rgbd
 *
 * The rgbd (linemod) API passes cv::Ptr<cv::linemod::Modality> objects into
 * cv::linemod::Detector.  mexopencv exposes the modalities as independent
 * handle classes, so we keep a process-wide registry mapping MATLAB object
 * ids to the underlying modality pointers.
 */
#ifndef MEXOPENCV_RGBD_HPP
#define MEXOPENCV_RGBD_HPP

#include "mexopencv.hpp"
#include "opencv2/rgbd/linemod.hpp"

namespace mexopencv {
namespace rgbd {

/// Register a modality and return a new object id
int addModality(const cv::Ptr<cv::linemod::Modality>& m);

/// Retrieve a modality by object id; throws if not found
cv::Ptr<cv::linemod::Modality> getModality(int id);

/// Remove a modality by object id; throws if not found
bool eraseModality(int id);

} // namespace rgbd
} // namespace mexopencv

#endif
