/**
 * @file mexopencv_callback.hpp
 * @brief RAII helpers for interpreted MATLAB callbacks
 *
 * Callback results must be validated before use, input arrays must be
 * destroyed on every path, and callback failures must propagate instead of
 * silently substituting zeros or default masks. These helpers are used only
 * from sequential OpenCV code paths; interpreted calls from OpenCV workers
 * remain forbidden.
 */
#ifndef MEXOPENCV_CALLBACK_HPP
#define MEXOPENCV_CALLBACK_HPP

#include "mexopencv.hpp"
#include <stdexcept>
#include <string>
#include <vector>

namespace mexopencv {
namespace callback {

/** Owning mxArray wrapper released with mxDestroyArray at scope exit. */
class Array
{
  public:
    explicit Array(mxArray *p = NULL) : p_(p) {}
    ~Array() { if (p_) mxDestroyArray(p_); }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    mxArray *get() const { return p_; }

  private:
    mxArray *p_;
};

/** Adopt an MxArray object pointer into an owning callback::Array. */
inline Array adopt(const MxArray& arr)
{
    return Array(const_cast<mxArray*>(
        static_cast<const mxArray*>(arr)));
}

/** Evaluate val = feval(fun, arg) with one input argument. */
inline Array feval(const Array& fun, const Array& arg,
    const char *context)
{
    mxArray *lhs = NULL;
    mxArray *rhs[2] = { fun.get(), arg.get() };
    if (mexCallMATLAB(1, &lhs, 2, rhs, "feval") != 0) {
        if (lhs)
            mxDestroyArray(lhs);
        throw std::runtime_error(std::string(context) +
            ": MATLAB callback failed");
    }
    if (!lhs)
        throw std::runtime_error(std::string(context) +
            ": MATLAB callback returned null");
    return Array(lhs);
}

/** Evaluate val = feval(fun, arg1, arg2) with two input arguments. */
inline Array feval3(const Array& fun, const Array& arg1, const Array& arg2,
    const char *context)
{
    mxArray *lhs = NULL;
    mxArray *rhs[3] = { fun.get(), arg1.get(), arg2.get() };
    if (mexCallMATLAB(1, &lhs, 3, rhs, "feval") != 0) {
        if (lhs)
            mxDestroyArray(lhs);
        throw std::runtime_error(std::string(context) +
            ": MATLAB callback failed");
    }
    if (!lhs)
        throw std::runtime_error(std::string(context) +
            ": MATLAB callback returned null");
    return Array(lhs);
}

/** Check a callback result is a finite real scalar. */
inline double toScalarDouble(const Array& res, const char *context)
{
    const MxArray r(res.get());
    if (!r.isDenseReal() || r.numel() != 1)
        throw std::runtime_error(std::string(context) +
            ": callback result must be a real scalar");
    const double v = r.at<double>(0);
    if (!MxArray::isFinite(v))
        throw std::runtime_error(std::string(context) +
            ": callback result must be finite");
    return v;
}

/** Check a callback result is a finite real dense vector of n elements. */
inline std::vector<double> toVectorDouble(const Array& res, mwSize n,
    const char *context)
{
    const MxArray r(res.get());
    if (!r.isDenseReal() || r.numel() != n)
        throw std::runtime_error(std::string(context) +
            ": callback result has an unexpected size");
    std::vector<double> v(r.toVector<double>());
    for (size_t i = 0; i < v.size(); ++i)
        if (!MxArray::isFinite(v[i]))
            throw std::runtime_error(std::string(context) +
                ": callback result must be finite");
    return v;
}

/** Check a callback result is a dense real array of len elements and
 *  convert it to an 8-bit single-channel mask of the requested size.
 */
inline cv::Mat toMaskU8(const Array& res, mwSize len, const cv::Size& size,
    const char *context)
{
    const std::vector<double> v = toVectorDouble(res, len, context);
    cv::Mat mask(size, CV_8U);
    for (int r = 0; r < mask.rows; ++r)
        for (int c = 0; c < mask.cols; ++c)
            mask.at<uchar>(r, c) = cv::saturate_cast<uchar>(
                v[static_cast<size_t>(r) + static_cast<size_t>(c) * mask.rows]);
    return mask;
}

}  // namespace callback
}  // namespace mexopencv

#endif // MEXOPENCV_CALLBACK_HPP