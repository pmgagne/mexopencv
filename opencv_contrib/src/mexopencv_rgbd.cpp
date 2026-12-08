/**
 * @file mexopencv_rgbd.cpp
 * @brief Common definitions for the rgbd module
 * @ingroup rgbd
 */
#include "mexopencv_rgbd.hpp"
#include <map>

namespace {
/// Last modality object id to allocate
int last_id = 0;
/// Modality object container
std::map<int, cv::Ptr<cv::linemod::Modality> > obj_;
}

namespace mexopencv {
namespace rgbd {

int addModality(const cv::Ptr<cv::linemod::Modality>& m)
{
    obj_[++last_id] = m;
    return last_id;
}

cv::Ptr<cv::linemod::Modality> getModality(int id)
{
    std::map<int, cv::Ptr<cv::linemod::Modality> >::const_iterator it =
        obj_.find(id);
    return (it == obj_.end()) ? cv::Ptr<cv::linemod::Modality>() : it->second;
}

bool eraseModality(int id)
{
    return (obj_.erase(id) > 0);
}

} // namespace rgbd
} // namespace mexopencv
