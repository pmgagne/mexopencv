/** Implementation of MxArray.
 * @file MxArray.cpp
 * @author Kota Yamaguchi
 * @date 2012
 */
#include "MxArray.hpp"

namespace {

/// Field names for cv::Moments.
const char *cv_moments_fields[24] = {
    "m00", "m10", "m01", "m20", "m11", "m02","m30", "m21", "m12", "m03",
    "mu20", "mu11", "mu02", "mu30", "mu21", "mu12", "mu03",
    "nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"};
/// Field names for cv::RotatedRect.
const char *cv_rotated_rect_fields[3] = {"center", "size", "angle"};
/// Field names for cv::TermCriteria.
const char *cv_term_criteria_fields[3] = {"type", "maxCount", "epsilon"};
/// Field names for cv::KeyPoint.
const char *cv_keypoint_fields[6] = {"pt", "size", "angle", "response",
                                     "octave", "class_id"};
/// Field names for cv::DMatch.
const char *cv_dmatch_fields[4] = {"queryIdx", "trainIdx", "imgIdx",
                                   "distance"};

/** Translate a MATLAB class to the equivalent native OpenCV depth.
 * @param classid data type of MATLAB's mxArray. e.g., \c mxDOUBLE_CLASS.
 * @return OpenCV depth, e.g. \c CV_32U.
 *
 * OpenCV 5 provides native 32-bit unsigned and 64-bit signed/unsigned
 * integer depths, so these classes are mapped without a signed cast.
 * Logical data keeps the historical CV_8U representation; CV_Bool inputs
 * are mapped back to logical in classIDOf().
 */
int depthOf(mxClassID classid)
{
    switch (classid) {
        case mxDOUBLE_CLASS:  return CV_64F;
        case mxSINGLE_CLASS:  return CV_32F;
        case mxINT8_CLASS:    return CV_8S;
        case mxUINT8_CLASS:   return CV_8U;
        case mxINT16_CLASS:   return CV_16S;
        case mxUINT16_CLASS:  return CV_16U;
        case mxINT32_CLASS:   return CV_32S;
        case mxUINT32_CLASS:  return CV_32U;
        case mxINT64_CLASS:   return CV_64S;
        case mxUINT64_CLASS:  return CV_64U;
        case mxLOGICAL_CLASS: return CV_8U;
        case mxCHAR_CLASS:
            mexErrMsgIdAndTxt("mexopencv:error",
                "char arrays have no real depth; convert to numeric first");
            break;
        default:
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unsupported MATLAB class ID %d", static_cast<int>(classid));
    }
    return CV_8U;  // unreachable
}

/** Translate a native OpenCV depth to a MATLAB class.
 * @param depth data depth of OpenCV's Mat class. e.g., \c CV_32U.
 * @return data type of MATLAB's mxArray. e.g., \c mxUINT32_CLASS.
 *
 * Half, bfloat16 and the FP8 family have no MATLAB storage class; half and
 * bfloat16 are widened exactly to single, while the FP8 depths are rejected.
 */
mxClassID classIDOf(int depth)
{
    switch (depth) {
        case CV_64F:   return mxDOUBLE_CLASS;
        case CV_32F:   return mxSINGLE_CLASS;
        case CV_8S:    return mxINT8_CLASS;
        case CV_8U:    return mxUINT8_CLASS;
        case CV_16S:   return mxINT16_CLASS;
        case CV_16U:   return mxUINT16_CLASS;
        case CV_32S:   return mxINT32_CLASS;
        case CV_32U:   return mxUINT32_CLASS;
        case CV_64S:   return mxINT64_CLASS;
        case CV_64U:   return mxUINT64_CLASS;
        case CV_Bool:  return mxLOGICAL_CLASS;
        case CV_16F:   return mxSINGLE_CLASS;
        case CV_16BF:  return mxSINGLE_CLASS;
        default:
            mexErrMsgIdAndTxt("mexopencv:error",
                "OpenCV depth %d has no supported MATLAB class", depth);
    }
    return mxUNKNOWN_CLASS;  // unreachable
}

/** Comparison operator for sparse matrix elements.
 * This functor sorts SparseMat nodes in column-major order.
 * Only meant to be used on arrays with 2 dimensions.
 */
struct CompareSparseMatNode {
    /// Comparison functor
    bool operator () (const cv::SparseMat::Node* rhs,
                      const cv::SparseMat::Node* lhs) const
    {
        // sort by column, then by row
        if (rhs->idx[1] < lhs->idx[1])
            return true;
        if (rhs->idx[1] == lhs->idx[1] && rhs->idx[0] < lhs->idx[0])
            return true;
        return false;
    }
};

/// Inverse TermCriteria type map for option processing.
const ConstMap<int, std::string> InvTermCritType = ConstMap<int, std::string>
    (cv::TermCriteria::COUNT,                       "Count")
    (cv::TermCriteria::EPS,                         "EPS")
    (cv::TermCriteria::COUNT+cv::TermCriteria::EPS, "Count+EPS");

/// TermCriteria type map for option processing.
const ConstMap<std::string, int> TermCritType = ConstMap<std::string, int>
    ("Count",     cv::TermCriteria::COUNT)
    ("EPS",       cv::TermCriteria::EPS)
    ("Count+EPS", cv::TermCriteria::COUNT+cv::TermCriteria::EPS);

/** Write a 2-D source into a column-major destination view.
 * @param src 2-D single-channel source, possibly strided.
 * @param classid destination MATLAB class.
 * @param destDepth destination single-channel depth.
 * @param dst preallocated transposed destination (cols x rows).
 */
static void writeTransposed(const cv::Mat& src, mxClassID classid,
    int destDepth, cv::Mat& dst)
{
    if (classid == mxLOGICAL_CLASS) {
        cv::Mat tmp;
        cv::compare(src, 0, tmp, cv::CMP_NE);
        tmp.setTo(1, tmp);
        cv::transpose(tmp, dst);
    }
    else if (src.depth() != destDepth) {
        cv::Mat tmp;
        src.convertTo(tmp, destDepth);
        cv::transpose(tmp, dst);
    }
    else
        cv::transpose(src, dst);
}

}  // anonymous namespace

MxArray& MxArray::operator=(const MxArray& rhs)
{
    if (this != &rhs)
        this->p_ = rhs.p_;
    return *this;
}

MxArray::MxArray(const int i)
    : p_(mxCreateDoubleScalar(static_cast<double>(i)))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
}

MxArray::MxArray(const double d)
    : p_(mxCreateDoubleScalar(d))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
}

MxArray::MxArray(const bool b)
    : p_(mxCreateLogicalScalar(b))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
}

MxArray::MxArray(const std::string& s)
    : p_(mxCreateString(s.c_str()))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
}

// works for any cv::Mat/cv::MatND (any combination of channels and dimensions)
MxArray::MxArray(const cv::Mat& mat, mxClassID classid)
{
    // determine classID of output array
    classid = (classid == mxUNKNOWN_CLASS) ? classIDOf(mat.depth()) : classid;

    // handle special case of empty input Mat by returning 0x0 array
    if (mat.empty()) {
        // TODO: maybe return empty array of same dimensions 0x1, 1x0x2, ...
        p_ = (classid == mxLOGICAL_CLASS) ?
            mxCreateLogicalMatrix(0, 0) :
            mxCreateNumericMatrix(0, 0, classid, mxREAL);
        if (!p_)
            mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
        return;
    }

    // A non-contiguous view (e.g. a ROI with row padding, or a sub-volume of
    // an N-D Mat) cannot be flattened through mat.data. Make an independent
    // contiguous copy first; the output never aliases the source buffer.
    cv::Mat input = mat.isContinuous() ? mat : mat.clone();

    // Create output mxArray (of specified type), equivalent to the input Mat
    if (input.dims < 1 || input.dims > CV_MAX_DIM)
        mexErrMsgIdAndTxt("mexopencv:error",
            "cv::Mat rank %d is not supported (max %d)",
            input.dims, CV_MAX_DIM);
    const mwSize cn = input.channels();
    checkedChannelCount(static_cast<int>(cn), "cv::Mat channels");
    const mwSize len = checkedSizeProduct(input.total(), cn,
        "cv::Mat element count");
    std::vector<mwSize> sz(input.size.p, input.size.p + input.dims);
    if (cn > 1)
        sz.push_back(cn);  // channels is treated as another dimension
    if (sz.size() == 1)
        sz.push_back(1);   // OpenCV 5 can produce 1-D Mats; map to 2-D

    // The direct 2-D path writes the final column-major buffer in place and
    // needs the natural dimension order. Higher ranks keep the generic path,
    // which allocates the reversed order and rearranges it with PERMUTE.
    const bool directPath = (input.dims == 2);
    if (!directPath)
        std::reverse(sz.begin(), sz.end());  // row vs. column major order
    if (classid == mxLOGICAL_CLASS)
        p_ = mxCreateLogicalArray(sz.size(), &sz[0]);
    else
        p_ = mxCreateNumericArray(sz.size(), &sz[0], classid, mxREAL);
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");

    if (directPath) {
        const int destDepth = depthOf(classid);
        const int destType = CV_MAKETYPE(destDepth, 1);
        uchar *dst = static_cast<uchar*>(mxGetData(p_));
        const size_t destElem = static_cast<size_t>(mxGetElementSize(p_));
        const int rows = input.size[0];
        const int cols = input.size[1];
        const size_t plane = static_cast<size_t>(rows) * cols;
        std::vector<cv::Mat> chans;
        if (cn > 1)
            cv::split(input, chans);  // one pass over interleaved data
        for (mwSize ch = 0; ch < cn; ++ch) {
            const cv::Mat& src = (cn == 1) ? input : chans[ch];
            cv::Mat dstView(cols, rows, destType,
                dst + ch*plane*destElem);
            writeTransposed(src, classid, destDepth, dstView);
        }
        CV_DbgAssert(!isNull() && classID()==classid && numel()==len);
        return;
    }

    // fill output with values from input Mat
    // (linearized as a 1D-vector, both dimensions and channels)
    {
        // wrap destination data using a cv::Mat
        const int type = CV_MAKETYPE(depthOf(classid), 1); // destination type
        cv::Mat m(len, 1, type, mxGetData(p_));  // only creates Mat header

        // copy flattened input to output array (converting to specified type)
        const cv::Mat mat0(len, 1, input.depth(), input.data); // no data copying
        if (classid == mxLOGICAL_CLASS) {
            // OpenCV's logical true is any nonzero, while MATLAB's true is 1
            cv::compare(mat0, 0, m, cv::CMP_NE); // values either 0 or 255
            m.setTo(1, m);  // values either 0 or 1 (CV_8U)
        }
        else
            mat0.convertTo(m, type);
    }

    // rearrange dimensions of mxArray by calling PERMUTE from MATLAB. We want
    // to convert from row-major order (C-style, last dim changes fastest) to a
    // column-major order (MATLAB-style, first dim changes fastest). This will
    // handle all cases of cv::Mat as multi-channels and/or multi-dimensions.
    std::vector<double> order;
    order.reserve(sz.size());
    for (int i=sz.size(); i>0; i--)
        order.push_back(i);

    // CALL: out = permute(in, ndims(in):-1:1)
    mxArray *lhs, *rhs[2];
    rhs[0] = const_cast<mxArray*>(p_);
    rhs[1] = MxArray(order);
    lhs = NULL;              // new data copy will be returned
    if (mexCallMATLAB(1, &lhs, 2, rhs, "permute") != 0)
        mexErrMsgIdAndTxt("mexopencv:error", "Error calling permute");
    p_ = lhs;
    mxDestroyArray(rhs[0]);  // discard old copy
    mxDestroyArray(rhs[1]);
    CV_DbgAssert(!isNull() && classID()==classid && numel()==len);
}

MxArray::MxArray(const cv::SparseMat& mat)
{
    // MATLAB only supports 2D sparse arrays of class double
    if (mat.dims() != 2 || mat.channels() != 1)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Not a 2D 1-channel sparse matrix");
    /*
    else {
        //TODO: convert cv::SparseMat to dense cv::Mat to dense mxArray
        Mat m;
        mat.copyTo(m);  // mat.convertTo(m);
        *this = MxArray(m);
        return;
    }
    */

    // create sparse array of same dimensions and capacity
    const mwSize m = mat.size(0), n = mat.size(1), nnz = mat.nzcount();
    p_ = mxCreateSparse(m, n, nnz, mxREAL);
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");

    // get pointers to data (PR, IR, JC)
    mwIndex *ir = mxGetIr(p_);  // array of length nzmax
    mwIndex *jc = mxGetJc(p_);  // array of length n+1
    double *pr = mxGetPr(p_);   // array of length nzmax
    if (!jc)
        mexErrMsgIdAndTxt("mexopencv:error", "Null pointer error");
    if (nnz == 0) {
        // No entries: IR/PR may be null for a zero-length buffer. Jc still
        // has n+1 entries, all zero.
        for (mwIndex j = 0; j <= n; ++j)
            jc[j] = 0;
        return;
    }
    if (!ir || !pr)
        mexErrMsgIdAndTxt("mexopencv:error", "Null pointer error");

    // collect SparseMat nodes. They are enumerated semi-randomly
    // (iterator returns them in an order based on their hash value)
    std::vector<const cv::SparseMat::Node*> nodes;
    nodes.reserve(nnz);
    for (cv::SparseMat::const_iterator it = mat.begin(); it != mat.end(); ++it)
        nodes.push_back(it.node());
    // sort the nodes in a column-major order before we put elems into mxArray
    std::sort(nodes.begin(), nodes.end(), CompareSparseMatNode());

    // Copy data by converting from (row,col,val) triplets to CSC format
    jc[0] = 0;
    for (mwIndex i = 0; i < nodes.size(); ++i) {
        const mwIndex row = nodes[i]->idx[0], col = nodes[i]->idx[1];
        ir[i] = row;
        jc[col+1] = i+1;
        // val = mat(row,col), up-casting value to double
        switch (mat.depth()) {
            case CV_8U:
                pr[i] = static_cast<double>(mat.value<uchar>(nodes[i]));
                break;
            case CV_8S:
                pr[i] = static_cast<double>(mat.value<schar>(nodes[i]));
                break;
            case CV_16U:
                pr[i] = static_cast<double>(mat.value<ushort>(nodes[i]));
                break;
            case CV_16S:
                pr[i] = static_cast<double>(mat.value<short>(nodes[i]));
                break;
            case CV_32S:
                pr[i] = static_cast<double>(mat.value<int>(nodes[i]));
                break;
            case CV_32F:
                pr[i] = static_cast<double>(mat.value<float>(nodes[i]));
                break;
            case CV_64F:
                pr[i] = mat.value<double>(nodes[i]);
                break;
            default:
                break;  // should never reach this case
        }
    }
    // fill indices in JC array where columns were empty and had no values
    for (mwIndex i = 1; i < n+1; ++i) {
        if (jc[i] == 0)
            jc[i] = jc[i-1];
    }
    //CV_DbgAssert(jc[0] == 0 && jc[n] == nnz);  // sanity check
}

MxArray::MxArray(const cv::Moments& m)
    : p_(mxCreateStructMatrix(1, 1, 24, cv_moments_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    set("m00",  m.m00);
    set("m10",  m.m10);
    set("m01",  m.m01);
    set("m20",  m.m20);
    set("m11",  m.m11);
    set("m02",  m.m02);
    set("m30",  m.m30);
    set("m12",  m.m12);
    set("m21",  m.m21);
    set("m03",  m.m03);
    set("mu20", m.mu20);
    set("mu11", m.mu11);
    set("mu02", m.mu02);
    set("mu30", m.mu30);
    set("mu21", m.mu21);
    set("mu12", m.mu12);
    set("mu03", m.mu03);
    set("nu20", m.nu20);
    set("nu11", m.nu11);
    set("nu02", m.nu02);
    set("nu30", m.nu30);
    set("nu21", m.nu21);
    set("nu12", m.nu12);
    set("nu03", m.nu03);
}

MxArray::MxArray(const cv::KeyPoint& p)
    : p_(mxCreateStructMatrix(1, 1, 6, cv_keypoint_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    set("pt",       p.pt);
    set("size",     p.size);
    set("angle",    p.angle);
    set("response", p.response);
    set("octave",   p.octave);
    set("class_id", p.class_id);
}

template<>
void MxArray::fromVector(const std::vector<char>& v)
{
    const mwSize size[] = {1, static_cast<mwSize>(v.size())};
    p_ = mxCreateCharArray(2, size);
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    std::copy(v.begin(), v.end(), mxGetChars(p_));
}

template<>
void MxArray::fromVector(const std::vector<bool>& v)
{
    p_ = mxCreateLogicalMatrix(1, v.size());
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    std::copy(v.begin(), v.end(), mxGetLogicals(p_));
}

template <>
MxArray::MxArray(const std::vector<cv::KeyPoint>& v)
    : p_(mxCreateStructMatrix(1, v.size(), 6, cv_keypoint_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    for (mwIndex i = 0; i < v.size(); ++i) {
        set("pt",       v[i].pt,       i);
        set("size",     v[i].size,     i);
        set("angle",    v[i].angle,    i);
        set("response", v[i].response, i);
        set("octave",   v[i].octave,   i);
        set("class_id", v[i].class_id, i);
    }
}

MxArray::MxArray(const cv::DMatch& m)
    : p_(mxCreateStructMatrix(1, 1, 4, cv_dmatch_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    set("queryIdx", m.queryIdx);
    set("trainIdx", m.trainIdx);
    set("imgIdx",   m.imgIdx);
    set("distance", m.distance);
}

template <>
MxArray::MxArray(const std::vector<cv::DMatch>& v)
    : p_(mxCreateStructMatrix(1, v.size(), 4, cv_dmatch_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    for (mwIndex i = 0; i < v.size(); ++i) {
        set("queryIdx", v[i].queryIdx, i);
        set("trainIdx", v[i].trainIdx, i);
        set("imgIdx",   v[i].imgIdx,   i);
        set("distance", v[i].distance, i);
    }
}

MxArray::MxArray(const cv::RotatedRect& r)
    : p_(mxCreateStructMatrix(1, 1, 3, cv_rotated_rect_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    set("center", r.center);
    set("size",   r.size);
    set("angle",  r.angle);
}

template <>
MxArray::MxArray(const std::vector<cv::RotatedRect>& v)
    : p_(mxCreateStructMatrix(1, v.size(), 3, cv_rotated_rect_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    for (mwIndex i = 0; i < v.size(); ++i) {
        set("center", v[i].center, i);
        set("size",   v[i].size,   i);
        set("angle",  v[i].angle,  i);
    }
}

MxArray::MxArray(const cv::TermCriteria& t)
    : p_(mxCreateStructMatrix(1, 1, 3, cv_term_criteria_fields))
{
    if (!p_)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    set("type",     InvTermCritType[t.type]);
    set("maxCount", t.maxCount);
    set("epsilon",  t.epsilon);
}

MxArray MxArray::clone() const
{
    checkNotNull("clone");
    mxArray *pm = mxDuplicateArray(p_);
    if (!pm)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    return MxArray(pm);
}

int MxArray::toInt() const
{
    checkDenseData("toInt");
    if (numel() != 1)
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not a scalar");
    const double v = at<double>(0);
    if (!std::isfinite(v))
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not finite");
    if (std::floor(v) != v)
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not an integer");
    if (v < static_cast<double>(std::numeric_limits<int>::min()) ||
        v > static_cast<double>(std::numeric_limits<int>::max()))
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray is outside the representable int range");
    return static_cast<int>(v);
}

double MxArray::toDouble() const
{
    checkDenseData("toDouble");
    if (numel() != 1)
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not a scalar");
    return at<double>(0);
}

float MxArray::toFloat() const
{
    checkDenseData("toFloat");
    if (numel() != 1)
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not a scalar");
    return at<float>(0);
}

bool MxArray::toBool() const
{
    checkDenseData("toBool");
    if (numel() != 1)
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not a scalar");
    return at<bool>(0);
}

std::string MxArray::toString() const
{
    checkNotNull("toString");
    if (!isChar())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray not of type char");
    char *pc = mxArrayToString(p_);
    if (!pc)
        mexErrMsgIdAndTxt("mexopencv:error", "Null pointer error");
    std::string s(pc);
    mxFree(pc);
    return s;
}

cv::Mat MxArray::toMat(int depth) const
{
    checkDenseData("toMat");
    CV_Assert(isNumeric() || isLogical() || isChar());

    // OpenCV 5 rejects an empty input in cv::merge; an empty array maps to an
    // empty cv::Mat.
    if (isEmpty())
        return cv::Mat();

    if (ndims() > CV_MAX_DIM)
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray rank %d is not supported (max %d)",
            static_cast<int>(ndims()), CV_MAX_DIM);

    // the rest of this function works fine for 2D and 3D arrays, but for
    // higher ND-arrays the order of dimensions is not right (the std::swap
    // below is only intended for 2d array).
    // So instead we use MxArray::toMatND on the input ND-array and then
    // convert the last dimension of the MatND into channels.
    if (ndims() > 3) {
        cv::Mat matnd(toMatND(depth));  // ND-array, 1-channel
        CV_DbgAssert(matnd.isContinuous() && matnd.dims == static_cast<int>(ndims()) && matnd.channels() == 1);
        std::vector<int> d(matnd.size.p, matnd.size.p + matnd.dims);
        const int cn = checkedChannelCount(d.back(), "toMat channels");
        return matnd.reshape(cn, d.size()-1, &d[0]);
    }

    // Create cv::Mat object (of the specified depth), equivalent to mxArray.
    // At this point we create either a 2-dim with 1-channel mat, or a 2-dim
    // with multi-channels mat. Multi-dims case is handled above.
    // Dimensions are narrowed to int only after an explicit range check.
    std::vector<int> d;
    d.reserve(ndims());
    for (mwSize i = 0; i < ndims(); i++)
        d.push_back(checkedIntSize(dims()[i], "MxArray dimension"));
    const mwSize matndims = (d.size()>2) ? d.size()-1 : d.size();
    const int nchannels = (d.size()>2) ?
        checkedChannelCount(d.back(), "toMat channels") : 1;
    depth = (depth == MxAUTO_DEPTH) ? depthOf(classID()) :
        checkedDepth(depth, "toMat depth");
    std::swap(d[0], d[1]);
    cv::Mat mat(checkedIntSize(matndims, "toMat rank"), &d[0],
        CV_MAKETYPE(depth, nchannels));
    // Copy each channel from mxArray to Mat (converting to specified depth),
    // as in: channels[i] <- cast_to_mat_depth(p_(:,:,i))
    std::vector<cv::Mat> channels(nchannels);
    std::vector<mwSize> si(d.size(), 0);                 // subscript index
    const int type = CV_MAKETYPE(depthOf(classID()), 1); // Source type
    const int destType = CV_MAKETYPE(depth, 1);          // Destination type
    for (mwIndex i = 0; i < static_cast<mwIndex>(nchannels); ++i) {
        si[si.size() - 1] = i;                   // last dim is a channel idx
        void *pd = reinterpret_cast<void*>(
            reinterpret_cast<size_t>(mxGetData(p_)) +
            mxGetElementSize(p_)*subs(si));      // ptr to i-th channel data
        const cv::Mat m(checkedIntSize(matndims, "toMat rank"), &d[0],
            type, pd);                           // only creates Mat headers
        // Read from mxArray through m, writing into channels[i].
        // When the source depth already matches the destination, transpose the
        // column-major view directly and skip the redundant convertTo copy.
        // Otherwise cv::Mat::convertTo saturates to the destination depth
        // (rounding floating-point values first) instead of wrapping around.
        // This is the data policy; it is distinct from the finite/integral/
        // range checks applied to integer parameters by toInt().
        if (m.depth() == depth)
            cv::transpose(m, channels[i]);
        else {
            cv::Mat tmp;
            m.convertTo(tmp, destType);
            cv::transpose(tmp, channels[i]);
        }
    }
    // Merge channels back into one cv::Mat array
    cv::merge(channels, mat);
    return mat;
}

// works for any number of dimensions
cv::MatND MxArray::toMatND(int depth) const
{
    checkDenseData("toMatND");
    CV_Assert(isNumeric() || isLogical() || isChar());
    if (ndims() > CV_MAX_DIM)
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray rank %d is not supported (max %d)",
            static_cast<int>(ndims()), CV_MAX_DIM);

    // rearrange ND-array from MATLAB-style (column-major order, first dim
    // changes fastest) to C-style (row-major order, last dim changes fastest)
    // by calling PERMUTE from MATLAB.
    std::vector<double> order;
    order.reserve(ndims());
    for (int i=ndims(); i>0; i--)
        order.push_back(i);

    // CALL: out = permute(in, ndims(in):-1:1)
    mxArray *lhs, *rhs[2];
    rhs[0] = const_cast<mxArray*>(p_);
    rhs[1] = MxArray(order);
    lhs = NULL;    // new data copy will be returned
    if (mexCallMATLAB(1, &lhs, 2, rhs, "permute") != 0)
        mexErrMsgIdAndTxt("mexopencv:error", "Error calling permute");
    mxDestroyArray(rhs[1]);
    CV_DbgAssert(lhs!=NULL && mxGetClassID(lhs)==classID() &&
        mxGetNumberOfElements(lhs)==numel());

    // Create output cv::MatND object of the specified depth, and of same size
    // as mxArray. This is a single-channel multi-dimensional array.
    std::vector<int> d;
    d.reserve(ndims());
    for (mwSize i = 0; i < ndims(); i++)
        d.push_back(checkedIntSize(dims()[i], "MxArray dimension"));
    depth = (depth == MxAUTO_DEPTH) ? depthOf(classID()) :
        checkedDepth(depth, "toMatND depth");
    cv::MatND mat(checkedIntSize(d.size(), "toMatND rank"), &d[0],
        CV_MAKETYPE(depth, 1));

    // Copy data from mxArray to cv::MatND (converting to specified depth)
    {
        // wrap source data using a cv::Mat (only creates header, data shared)
        const int type = CV_MAKETYPE(depthOf(classID()), 1);  // source type
        const cv::MatND m(d.size(), &d[0], type, mxGetData(lhs));

        // Read from mxArray through m, writing into mat
        m.convertTo(mat, CV_MAKETYPE(depth, 1));
    }

    // clean temporary copy, and return result
    mxDestroyArray(lhs);
    return mat;
}

cv::SparseMat MxArray::toSparseMat(int depth) const
{
    checkNotNull("toSparseMat");
    // check if it's sparse. MATLAB only has 2D double sparse arrays.
    if (!isSparse() || !isDouble() || isComplex() || ndims() != 2)
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray is not real 2D double sparse");

    // create cv::SparseMat of same size and requested depth
    depth = (depth == MxAUTO_DEPTH) ? depthOf(classID()) :
        checkedDepth(depth, "toSparseMat depth");
    const mwSize m = rows(), n = cols();
    const int dims[] = {checkedIntSize(m, "sparse rows"),
        checkedIntSize(n, "sparse cols")};
    cv::SparseMat mat(2, dims, depth);

    // get pointers to data (PR, IR, JC)
    const mwIndex *ir = mxGetIr(p_);  // array of length nzmax
    const mwIndex *jc = mxGetJc(p_);  // array of length n+1
    const double *pr = mxGetPr(p_);   // array of length nzmax
    if (!jc)
        mexErrMsgIdAndTxt("mexopencv:error", "Null pointer error");
    // IR/PR may be null for an empty sparse array; only require them when
    // there is at least one stored entry.
    if (jc[n] > 0 && (!ir || !pr))
        mexErrMsgIdAndTxt("mexopencv:error", "Null pointer error");

    // copy data by converting from CSC format to (row,col,val) triplets
    for (mwIndex j = 0; j < n; ++j) {
        // JC contains indices into PR and IR of the first non-zero value in a column
        const mwIndex start = jc[j], end = jc[j+1];
        for (mwIndex i = start; i < end; ++i) {
            // mat(row,col) = val, casting double value to depth
            //TODO: consider using cv::saturate_cast instead of static_cast
            switch (mat.depth()) {
                case CV_8U:
                    mat.ref<uchar>(ir[i], j) = static_cast<uchar>(pr[i]);
                    break;
                case CV_8S:
                    mat.ref<schar>(ir[i], j) = static_cast<schar>(pr[i]);
                    break;
                case CV_16U:
                    mat.ref<ushort>(ir[i], j) = static_cast<ushort>(pr[i]);
                    break;
                case CV_16S:
                    mat.ref<short>(ir[i], j) = static_cast<short>(pr[i]);
                    break;
                case CV_32S:
                    mat.ref<int>(ir[i], j) = static_cast<int>(pr[i]);
                    break;
                case CV_32F:
                    mat.ref<float>(ir[i], j) = static_cast<float>(pr[i]);
                    break;
                case CV_64F:
                    mat.ref<double>(ir[i], j) = pr[i];
                    break;
                default:
                    break;  // should never reach this case
            }
        }
    }
    //CV_DbgAssert(mat.nzcount() == nzmax());  // sanity check
    return mat;
}

cv::Moments MxArray::toMoments(mwIndex index) const
{
    checkNotNull("toMoments");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    // the muXX and nuXX are computed from mXX
    return cv::Moments(
        (isField("m00")) ? at("m00", index).toDouble() : 0,
        (isField("m10")) ? at("m10", index).toDouble() : 0,
        (isField("m01")) ? at("m01", index).toDouble() : 0,
        (isField("m20")) ? at("m20", index).toDouble() : 0,
        (isField("m11")) ? at("m11", index).toDouble() : 0,
        (isField("m02")) ? at("m02", index).toDouble() : 0,
        (isField("m30")) ? at("m30", index).toDouble() : 0,
        (isField("m21")) ? at("m21", index).toDouble() : 0,
        (isField("m12")) ? at("m12", index).toDouble() : 0,
        (isField("m03")) ? at("m03", index).toDouble() : 0
    );
}

cv::KeyPoint MxArray::toKeyPoint(mwIndex index) const
{
    checkNotNull("toKeyPoint");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    return cv::KeyPoint(
        at("pt",   index).toPoint2f(),
        at("size", index).toFloat(),
        (isField("angle"))    ? at("angle",    index).toFloat()  : -1,
        (isField("response")) ? at("response", index).toFloat()  :  0,
        (isField("octave"))   ? at("octave",   index).toInt()    :  0,
        (isField("class_id")) ? at("class_id", index).toInt()    : -1
    );
}

cv::DMatch MxArray::toDMatch(mwIndex index) const
{
    checkNotNull("toDMatch");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    return cv::DMatch(
        (isField("queryIdx")) ? at("queryIdx", index).toInt()    : 0,
        (isField("trainIdx")) ? at("trainIdx", index).toInt()    : 0,
        (isField("imgIdx"))   ? at("imgIdx",   index).toInt()    : 0,
        (isField("distance")) ? at("distance", index).toFloat()  : 0
    );
}

cv::Range MxArray::toRange() const
{
    checkNotNull("toRange");
    cv::Range r;
    if (isNumeric() && numel()==2)
        r = cv::Range(at<int>(0), at<int>(1));
    else if (isChar() && toString()==":")
        r = cv::Range::all();
    else
        mexErrMsgIdAndTxt("mexopencv:error", "Invalid range value");
    return r;
}

cv::RotatedRect MxArray::toRotatedRect(mwIndex index) const
{
    checkNotNull("toRotatedRect");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    cv::RotatedRect rr;
    if (isField("center")) rr.center = at("center", index).toPoint_<float>();
    if (isField("size"))   rr.size   = at("size",   index).toSize_<float>();
    if (isField("angle"))  rr.angle  = at("angle",  index).toFloat();
    return rr;
}

cv::TermCriteria MxArray::toTermCriteria(mwIndex index) const
{
    checkNotNull("toTermCriteria");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    const MxArray _type(at("type", index));
    return cv::TermCriteria(
        (_type.isChar()) ? TermCritType[_type.toString()] : _type.toInt(),
        at("maxCount", index).toInt(),
        at("epsilon", index).toDouble()
    );
}

std::string MxArray::fieldname(int fieldnumber) const
{
    checkNotNull("fieldname");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    const char *fname = mxGetFieldNameByNumber(p_, fieldnumber);
    if (!fname)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Failed to get field name at %d\n", fieldnumber);
    return std::string(fname);
}

std::vector<std::string> MxArray::fieldnames() const
{
    checkNotNull("fieldnames");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not a struct array");
    const mwSize n = nfields();
    std::vector<std::string> v;
    v.reserve(n);
    for (mwIndex i = 0; i < n; ++i)
        v.push_back(fieldname(i));
    return v;
}

mwIndex MxArray::subs(mwIndex i, mwIndex j) const
{
    checkNotNull("subs");
    if (i >= rows() || j >= cols())
        mexErrMsgIdAndTxt("mexopencv:error", "Subscript out of range");
    mwIndex si[] = {i, j};
    return mxCalcSingleSubscript(p_, 2, si);
}

mwIndex MxArray::subs(const std::vector<mwIndex>& si) const
{
    checkNotNull("subs");
    std::vector<mwIndex> v(si);
    return mxCalcSingleSubscript(p_, si.size(), (!v.empty() ? &v[0] : NULL));
}

MxArray MxArray::at(const std::string& fieldName, mwIndex index) const
{
    checkNotNull("at");
    if (!isStruct())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not struct");
    if (numel() <= index)
        mexErrMsgIdAndTxt("mexopencv:error", "Index out of range");
    const mxArray* pm = mxGetField(p_, index, fieldName.c_str());
    if (!pm)
        mexErrMsgIdAndTxt("mexopencv:error",
            "Field '%s' doesn't exist", fieldName.c_str());
    return MxArray(pm);
}

template <>
MxArray MxArray::at(mwIndex index) const
{
    checkNotNull("at");
    if (!isCell())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not cell");
    if (numel() <= index)
        mexErrMsgIdAndTxt("mexopencv:error", "Index out of range");
    return MxArray(mxGetCell(p_, index));
}

template <>
void MxArray::set(mwIndex index, const MxArray& value)
{
    checkNotNull("set");
    if (!isCell())
        mexErrMsgIdAndTxt("mexopencv:error", "MxArray is not cell");
    if (numel() <= index)
        mexErrMsgIdAndTxt("mexopencv:error", "Index out of range");
    mxSetCell(const_cast<mxArray*>(p_), index, static_cast<mxArray*>(value));
}

template <>
std::vector<MxArray> MxArray::toVector() const
{
    checkNotNull("toVector");
    std::vector<MxArray> v;
    if (isCell()) {
        const mwSize n = numel();
        v.reserve(n);
        for (mwIndex i = 0; i < n; ++i)
            //v.push_back(at<MxArray>(i));
            v.push_back(MxArray(mxGetCell(p_, i)));
    }
    else
        v.push_back(*this);
    return v;
}

template <>
std::vector<std::string> MxArray::toVector() const
{
    return toVector(
        std::mem_fn(&MxArray::toString));
}

template <>
std::vector<cv::Mat> MxArray::toVector() const
{
    const std::vector<MxArray> v(toVector<MxArray>());
    std::vector<cv::Mat> vm;
    vm.reserve(v.size());
    for (std::vector<MxArray>::const_iterator it = v.begin(); it != v.end(); ++it)
        vm.push_back(it->toMat());
    return vm;
}

template <>
std::vector<cv::Point> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Point> vp;
        if (numel() == 2)
            vp.push_back(toPoint());
        else
            toMat(CV_32S).reshape(2, 0).copyTo(vp);
        return vp;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toPoint_<int>));
    }
}

template <>
std::vector<cv::Point2f> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Point2f> vp;
        if (numel() == 2)
            vp.push_back(toPoint2f());
        else
            toMat(CV_32F).reshape(2, 0).copyTo(vp);
        return vp;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toPoint_<float>));
    }
}

template <>
std::vector<cv::Point2d> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Point2d> vp;
        if (numel() == 2)
            vp.push_back(toPoint_<double>());
        else
            toMat(CV_64F).reshape(2, 0).copyTo(vp);
        return vp;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toPoint_<double>));
    }
}

template <>
std::vector<cv::Point3i> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Point3i> vp;
        if (numel() == 3)
            vp.push_back(toPoint3_<int>());
        else
            toMat(CV_32S).reshape(3, 0).copyTo(vp);
        return vp;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toPoint3_<int>));
    }
}

template <>
std::vector<cv::Point3f> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Point3f> vp;
        if (numel() == 3)
            vp.push_back(toPoint3f());
        else
            toMat(CV_32F).reshape(3, 0).copyTo(vp);
        return vp;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toPoint3_<float>));
    }
}

template <>
std::vector<cv::Point3d> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Point3d> vp;
        if (numel() == 3)
            vp.push_back(toPoint3_<double>());
        else
            toMat(CV_64F).reshape(3, 0).copyTo(vp);
        return vp;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toPoint3_<double>));
    }
}

template <>
std::vector<cv::Size> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Size> vs;
        if (numel() == 2)
            vs.push_back(toSize());
        else
            toMat(CV_32S).reshape(2, 0).copyTo(vs);
        return vs;
    }
    else {
        return toVector(
            std::mem_fn(&MxArray::toSize));
    }
}

template <>
std::vector<cv::Rect> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Rect> vr;
        if (numel() == 4)
            vr.push_back(toRect());
        else
            toMat(CV_32S).reshape(4, 0).copyTo(vr);
        return vr;
    }
    else {
        return toVector(
            std::mem_fn(&MxArray::toRect));
    }
}

template <>
std::vector<cv::Vec2i> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Vec2i> vv;
        if (numel() == 2)
            vv.push_back(toVec<int,2>());
        else
            toMat(CV_32S).reshape(2, 0).copyTo(vv);
        return vv;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toVec<int,2>));
    }
}

template <>
std::vector<cv::Vec2f> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Vec2f> vv;
        if (numel() == 2)
            vv.push_back(toVec<float,2>());
        else
            toMat(CV_32F).reshape(2, 0).copyTo(vv);
        return vv;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toVec<float,2>));
    }
}

template <>
std::vector<cv::Vec3i> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Vec3i> vv;
        if (numel() == 3)
            vv.push_back(toVec<int,3>());
        else
            toMat(CV_32S).reshape(3, 0).copyTo(vv);
        return vv;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toVec<int,3>));
    }
}

template <>
std::vector<cv::Vec3f> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Vec3f> vv;
        if (numel() == 3)
            vv.push_back(toVec<float,3>());
        else
            toMat(CV_32F).reshape(3, 0).copyTo(vv);
        return vv;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toVec<float,3>));
    }
}

template <>
std::vector<cv::Vec4i> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Vec4i> vv;
        if (numel() == 4)
            vv.push_back(toVec<int,4>());
        else
            toMat(CV_32S).reshape(4, 0).copyTo(vv);
        return vv;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toVec<int,4>));
    }
}

template <>
std::vector<cv::Vec4f> MxArray::toVector() const
{
    checkNotNull("toVector");
    if (isNumeric()) {
        std::vector<cv::Vec4f> vv;
        if (numel() == 4)
            vv.push_back(toVec<float,4>());
        else
            toMat(CV_32F).reshape(4, 0).copyTo(vv);
        return vv;
    }
    else {
        return toVector(
            std::mem_fn(
                &MxArray::toVec<float,4>));
    }
}

template <>
std::vector<cv::RotatedRect> MxArray::toVector() const
{
    const mwSize n = numel();
    std::vector<cv::RotatedRect> v;
    v.reserve(n);
    if (isCell())
        for (mwIndex i = 0; i < n; ++i)
            v.push_back(at<MxArray>(i).toRotatedRect());
    else if (isStruct())
        for (mwIndex i = 0; i < n; ++i)
            v.push_back(toRotatedRect(i));
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray unable to convert to std::vector<cv::RotatedRect>");
    return v;
}

template <>
std::vector<cv::KeyPoint> MxArray::toVector() const
{
    const mwSize n = numel();
    std::vector<cv::KeyPoint> v;
    v.reserve(n);
    if (isCell())
        for (mwIndex i = 0; i < n; ++i)
            v.push_back(at<MxArray>(i).toKeyPoint());
    else if (isStruct())
        for (mwIndex i = 0; i < n; ++i)
            v.push_back(toKeyPoint(i));
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray unable to convert to std::vector<cv::KeyPoint>");
    return v;
}

template <>
std::vector<cv::DMatch> MxArray::toVector() const
{
    const mwSize n = numel();
    std::vector<cv::DMatch> v;
    v.reserve(n);
    if (isCell())
        for (mwIndex i = 0; i < n; ++i)
            v.push_back(at<MxArray>(i).toDMatch());
    else if (isStruct())
        for (mwIndex i = 0; i < n; ++i)
            v.push_back(toDMatch(i));
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "MxArray unable to convert to std::vector<cv::DMatch>");
    return v;
}
