/**
 * @file mexopencv_rgbd.cpp
 * @brief Common definitions for the rgbd module
 * @ingroup rgbd
 */
#include "mexopencv_rgbd.hpp"
#include "MxObjectRegistry.hpp"

namespace {
/// Per-MEX modality registry, one mexLock per live handle
MxObjectRegistry<cv::linemod::Modality> obj_;
}

namespace mexopencv {
namespace rgbd {

int addModality(const cv::Ptr<cv::linemod::Modality>& m)
{
    return obj_.add(m, "Modality");
}

cv::Ptr<cv::linemod::Modality> getModality(int id)
{
    return obj_.get(id, "Modality");
}

bool eraseModality(int id)
{
    obj_.erase(id, "Modality");
    return true;
}

} // namespace rgbd
} // namespace mexopencv
