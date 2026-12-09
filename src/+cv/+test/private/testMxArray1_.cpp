/**
 * @file testMxArray1_.cpp
 * @brief Unit tests for MxArray class
 * @author Amro
 * @ingroup test
 * @date 2015
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
using namespace std;
using namespace cv;

// Small hierarchy used to exercise registry type checks.
struct RegistryBase { virtual ~RegistryBase() {} };
struct RegistryDerived : RegistryBase {};
struct RegistryOther : RegistryBase {};

/** Map a MATLAB class name to its mxClassID for image contracts.
 * @param name MATLAB class name, e.g. "uint8".
 * @return corresponding mxClassID.
 */
/** Compare two cv::Mat for identical type, dimensions and element bytes.
 * Non-contiguous inputs are cloned first; this checks logical content, not
 * physical layout.
 */
static bool matEquals(const cv::Mat& a, const cv::Mat& b)
{
    if (a.dims != b.dims || a.type() != b.type())
        return false;
    for (int i = 0; i < a.dims; i++)
        if (a.size[i] != b.size[i])
            return false;
    const cv::Mat ac = a.isContinuous() ? a : a.clone();
    const cv::Mat bc = b.isContinuous() ? b : b.clone();
    const size_t nbytes = ac.total() * ac.elemSize();
    return nbytes == 0 || std::memcmp(ac.data, bc.data, nbytes) == 0;
}

/// Set by the destructor of the boundary unwind probe.
static bool boundary_unwound = false;
/// RAII probe used to verify destructor unwinding before translation.
struct BoundaryUnwindProbe {
    ~BoundaryUnwindProbe() { boundary_unwound = true; }
};

/** Convert a non-negative integral double to mwSize with range checks. */
static mwSize mwSizeFromDouble(double v, const char *context)
{
    if (!std::isfinite(v) || v < 0 || std::floor(v) != v)
        mexErrMsgIdAndTxt("mexopencv:error",
            "%s must be a non-negative integer", context);
    return static_cast<mwSize>(v);
}

/** Map a native OpenCV depth to its MATLAB class for the legacy path.
 * Test-only: mirrors the depth mapping used before L21.
 */
static mxClassID legacyClassID(int depth)
{
    switch (depth) {
        case CV_64F: return mxDOUBLE_CLASS;
        case CV_32F: return mxSINGLE_CLASS;
        case CV_8S:  return mxINT8_CLASS;
        case CV_8U:  return mxUINT8_CLASS;
        case CV_16S: return mxINT16_CLASS;
        case CV_16U: return mxUINT16_CLASS;
        case CV_32S: return mxINT32_CLASS;
        default:     return mxUINT8_CLASS;
    }
}

/** Legacy Mat -> MxArray conversion kept test-only to measure the direct 2-D
 * path (L21) against the previous implementation.
 *
 * This reproduces the pre-L21 algorithm: allocate the reversed dimension
 * order, linearize through mat.data, then rearrange with PERMUTE. It is
 * intentionally the "old" code and only valid for contiguous inputs; it must
 * not be used as a real conversion.
 */
static MxArray legacyFromMat(const cv::Mat& mat)
{
    const mxClassID classid = legacyClassID(mat.depth());
    const mwSize cn = mat.channels();
    const mwSize len = mat.total() * cn;
    std::vector<mwSize> sz(mat.size.p, mat.size.p + mat.dims);
    if (cn > 1)
        sz.push_back(cn);  // channels is treated as another dimension
    if (sz.size() == 1)
        sz.push_back(1);   // OpenCV 5 can produce 1-D Mats; map to 2-D
    std::reverse(sz.begin(), sz.end());  // row vs. column major order
    mxArray *p = (classid == mxLOGICAL_CLASS) ?
        mxCreateLogicalArray(sz.size(), &sz[0]) :
        mxCreateNumericArray(sz.size(), &sz[0], classid, mxREAL);
    if (!p)
        mexErrMsgIdAndTxt("mexopencv:error", "Allocation error");
    {
        const int type = CV_MAKETYPE(static_cast<int>(mat.depth()), 1);
        cv::Mat m(len, 1, type, mxGetData(p));       // destination header
        const cv::Mat mat0(len, 1, mat.depth(), mat.data);  // linearized view
        mat0.convertTo(m, type);
    }
    std::vector<double> order;
    order.reserve(sz.size());
    for (int i = static_cast<int>(sz.size()); i > 0; i--)
        order.push_back(i);
    mxArray *lhs, *rhs[2];
    rhs[0] = p;
    rhs[1] = MxArray(order);
    lhs = NULL;
    if (mexCallMATLAB(1, &lhs, 2, rhs, "permute") != 0)
        mexErrMsgIdAndTxt("mexopencv:error", "Error calling permute");
    mxDestroyArray(p);
    mxDestroyArray(rhs[1]);
    return MxArray(lhs);
}

/** Return a temporary 2x3 CV_64F matrix. */
static cv::Mat makeTemporaryMat()
{
    cv::Mat m(2, 3, CV_64F);
    for (int r = 0; r < m.rows; r++)
        for (int c = 0; c < m.cols; c++)
            m.at<double>(r, c) = r*10 + c;
    return m;
}

/** Return a temporary non-contiguous ROI of a temporary parent matrix. */
static cv::Mat makeTemporaryRoi()
{
    cv::Mat parent(5, 6, CV_64F);
    for (int r = 0; r < parent.rows; r++)
        for (int c = 0; c < parent.cols; c++)
            parent.at<double>(r, c) = r*10 + c;
    return cv::Mat(parent, Rect(2, 1, 4, 3));
}

/** Map a MATLAB class name to its mxClassID for image contracts.
 * @param name MATLAB class name, e.g. "uint8".
 * @return corresponding mxClassID.
 */
static mxClassID classid_from_name(const string& name)
{
    if (name == "uint8")   return mxUINT8_CLASS;
    if (name == "int8")    return mxINT8_CLASS;
    if (name == "uint16")  return mxUINT16_CLASS;
    if (name == "int16")   return mxINT16_CLASS;
    if (name == "uint32")  return mxUINT32_CLASS;
    if (name == "int32")   return mxINT32_CLASS;
    if (name == "uint64")  return mxUINT64_CLASS;
    if (name == "int64")   return mxINT64_CLASS;
    if (name == "single")  return mxSINGLE_CLASS;
    if (name == "double")  return mxDOUBLE_CLASS;
    if (name == "logical") return mxLOGICAL_CLASS;
    mexErrMsgIdAndTxt("mexopencv:error", "Unknown class name %s", name.c_str());
    return mxUNKNOWN_CLASS;  // unreachable
}

/**
 * Main entry called from Matlab
 * @param nlhs number of left-hand-side arguments
 * @param plhs pointers to mxArrays in the left-hand-side
 * @param nrhs number of right-hand-side arguments
 * @param prhs pointers to mxArrays in the right-hand-side
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs,
    const mxArray *prhs[])
{
    // Check the number of arguments
    nargchk(nrhs>=1);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);
    string method(rhs[0].toString());


    if (method == "from_scalar_int") {
        nargchk(nrhs==1 && nlhs<=1);
        int x = 5;
        MxArray arr(x);
        CV_Assert(arr.isDouble() && arr.ndims() == 2);  // arr.isInt32()
        CV_Assert(arr.numel() == 1 && arr.rows() == 1 && arr.cols() == 1);
        plhs[0] = arr;
    }
    else if (method == "from_scalar_double") {
        nargchk(nrhs==1 && nlhs<=1);
        double x = 3.14;
        MxArray arr(x);
        CV_Assert(arr.isDouble() && arr.ndims() == 2);
        CV_Assert(arr.numel() == 1 && arr.rows() == 1 && arr.cols() == 1);
        plhs[0] = arr;
    }
    else if (method == "from_scalar_bool") {
        nargchk(nrhs==1 && nlhs<=1);
        bool x = true;
        MxArray arr(x);
        CV_Assert(arr.isLogicalScalar() && arr.ndims() == 2);
        CV_Assert(arr.numel() == 1 && arr.rows() == 1 && arr.cols() == 1);
        plhs[0] = arr;
    }
    else if (method == "from_string") {
        nargchk(nrhs==1 && nlhs<=1);
        string str = "test";
        MxArray arr(str);
        CV_Assert(arr.isChar() && arr.ndims() == 2);
        CV_Assert(arr.numel() == str.size() && arr.rows() == 1 && arr.cols() == str.size());
        plhs[0] = arr;
    }
    else if (method == "toMat_row_vector") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        CV_Assert(m.depth() == CV_64F && m.channels() == 1);
        CV_Assert(m.total() == 10 && m.dims == 2 && m.rows == 1 && m.cols == 10);
        const double *data = m.ptr<double>();
        const size_t len = m.total() * m.channels();
        for (size_t i=0; i<len; i++)
            CV_Assert(data[i] == (i+1));
        plhs[0] = MxArray(true);
    }
    else if (method == "toMat_col_vector") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        CV_Assert(m.depth() == CV_64F && m.channels() == 1);
        CV_Assert(m.total() == 10 && m.dims == 2 && m.rows == 10 && m.cols == 1);
        const double *data = m.ptr<double>();
        const size_t len = m.total() * m.channels();
        for (size_t i=0; i<len; i++)
            CV_Assert(data[i] == (i+1));
        plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_row_vector") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat m(1, 10, CV_64F);
        for (int i = 0; i < 10; i++)
            m.at<double>(0, i) = i + 1;
        MxArray arr(m);
        CV_Assert(arr.isDouble() && arr.ndims() == 2);
        CV_Assert(arr.numel() == 10 && arr.rows() == 1 && arr.cols() == 10);
        plhs[0] = arr;
    }
    else if (method == "fromMat_col_vector") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat m(10, 1, CV_64F);
        for (int i = 0; i < 10; i++)
            m.at<double>(i, 0) = i + 1;
        MxArray arr(m);
        CV_Assert(arr.isDouble() && arr.ndims() == 2);
        CV_Assert(arr.numel() == 10 && arr.rows() == 10 && arr.cols() == 1);
        plhs[0] = arr;
    }
    else if (method == "validate_dense_real") {
        nargchk(nrhs==2 && nlhs<=1);
        validateDenseReal(rhs[1], "input");
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "validate_numeric_scalar") {
        nargchk(nrhs==2 && nlhs<=1);
        validateNumericScalar(rhs[1], "input");
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "validate_finite_integer_scalar") {
        nargchk(nrhs==2 && nlhs<=1);
        validateFiniteIntegerScalar(rhs[1], "input");
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "validate_matrix_shape") {
        nargchk(nrhs==4 && nlhs<=1);
        validateMatrixShape(rhs[1], rhs[2].toInt(), rhs[3].toInt(), "input");
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "validate_image") {
        nargchk(nrhs==4 && nlhs<=1);
        validateImage(rhs[1], classid_from_name(rhs[2].toString()),
            rhs[3].toInt(), "input");
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "roundtrip_dense") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        if (nlhs > 0) plhs[0] = MxArray(m);
    }
    else if (method == "convert_depth") {
        nargchk(nrhs==3 && nlhs<=1);
        Mat m(rhs[1].toMat(ClassNameMap[rhs[2].toString()]));
        if (nlhs > 0) plhs[0] = MxArray(m);
    }
    else if (method == "toMat_input") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        if (nlhs > 0) plhs[0] = MxArray(m);
    }
    else if (method == "toVector_double") {
        nargchk(nrhs==2 && nlhs<=1);
        vector<double> v(rhs[1].toVector<double>());
        if (nlhs > 0) plhs[0] = MxArray(static_cast<int>(v.size()));
    }
    else if (method == "at_double") {
        nargchk(nrhs==2 && nlhs<=1);
        double x = rhs[1].at<double>(0);
        if (nlhs > 0) plhs[0] = MxArray(x);
    }
    else if (method == "sparse_roundtrip") {
        nargchk(nrhs==2 && nlhs<=1);
        SparseMat sm(rhs[1].toSparseMat());
        CV_Assert(sm.size(0) == static_cast<int>(rhs[1].rows()));
        CV_Assert(sm.size(1) == static_cast<int>(rhs[1].cols()));
        MxArray out(sm);
        SparseMat sm2(out.toSparseMat());
        CV_Assert(sm2.nzcount() == sm.nzcount());
        for (SparseMat::const_iterator it = sm.begin(); it != sm.end(); ++it) {
            const SparseMat::Node* node = it.node();
            const double* v1 = sm.find<double>(node->idx);
            const double* v2 = sm2.find<double>(node->idx);
            CV_Assert(v1 && v2 && *v1 == *v2);
        }
        if (nlhs > 0) plhs[0] = out;
    }
    else if (method == "toVector_MxArray_len") {
        nargchk(nrhs==2 && nlhs<=1);
        vector<MxArray> v(rhs[1].toVector<MxArray>());
        if (nlhs > 0) plhs[0] = MxArray(static_cast<int>(v.size()));
    }
    else if (method == "empty_cell_check") {
        nargchk(nrhs==1 && nlhs<=1);
        vector<MxArray> v(MxArray::Cell(0,0).toVector<MxArray>());
        CV_Assert(v.empty());
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "empty_logical_from_mat") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat m;
        MxArray arr(m, mxLOGICAL_CLASS);
        CV_Assert(arr.isLogical() && arr.isEmpty() && arr.ndims() == 2);
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "toMat_empty_check") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        CV_Assert(m.empty());
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "toVector_empty_check") {
        nargchk(nrhs==2 && nlhs<=1);
        vector<double> v(rhs[1].toVector<double>());
        CV_Assert(v.empty());
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "null_toMat") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr((const mxArray*)NULL);
        Mat m(arr.toMat());
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "null_toVector") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr((const mxArray*)NULL);
        vector<double> v(arr.toVector<double>());
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "null_at") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr((const mxArray*)NULL);
        double x = arr.at<double>(0);
        if (nlhs > 0) plhs[0] = MxArray(x);
    }
    else if (method == "null_clone") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr((const mxArray*)NULL);
        MxArray c(arr.clone());
        if (nlhs > 0) plhs[0] = c;
    }
    else if (method == "null_toString") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr((const mxArray*)NULL);
        string s(arr.toString());
        if (nlhs > 0) plhs[0] = MxArray(s);
    }
    else if (method == "null_toSparseMat") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr((const mxArray*)NULL);
        SparseMat sm(arr.toSparseMat());
        if (nlhs > 0) plhs[0] = MxArray(sm);
    }
    else if (method == "uninitialized_cell_toMat") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray c = MxArray::Cell(1, 1);
        MxArray e = c.at<MxArray>(0);
        Mat m(e.toMat());
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "missing_field") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray s = MxArray::Struct();
        MxArray x = s.at("missing");
        if (nlhs > 0) plhs[0] = x;
    }
    else if (method == "registry_lifecycle") {
        nargchk(nrhs==1 && nlhs<=1);
        MxObjectRegistry<RegistryBase> reg;
        int id = reg.add(cv::makePtr<RegistryDerived>(), "test object");
        CV_Assert(reg.size() == 1 && reg.contains(id));
        CV_Assert(reg.isType<RegistryDerived>(id));
        CV_Assert(!reg.isType<RegistryOther>(id));
        CV_Assert(!reg.contains(id + 1000));
        CV_Assert(!reg.get(id, "test object").empty());
        reg.replace(id, cv::makePtr<RegistryDerived>(), "test object");
        CV_Assert(reg.size() == 1 && reg.contains(id));
        reg.erase(id, "test object");
        CV_Assert(reg.size() == 0 && !reg.contains(id));
        // several live handles, then balanced removal
        vector<int> ids;
        for (int i = 0; i < 4; ++i)
            ids.push_back(reg.add(cv::makePtr<RegistryDerived>(),
                "test object"));
        CV_Assert(reg.size() == 4);
        for (size_t i = 0; i < ids.size(); ++i)
            reg.erase(ids[i], "test object");
        CV_Assert(reg.size() == 0);
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "registry_add_empty") {
        nargchk(nrhs==1 && nlhs<=1);
        MxObjectRegistry<RegistryBase> reg;
        reg.add(Ptr<RegistryBase>(), "test object");
    }
    else if (method == "registry_get_unknown") {
        nargchk(nrhs==1 && nlhs<=1);
        MxObjectRegistry<RegistryBase> reg;
        reg.get(42, "test object");
    }
    else if (method == "registry_double_delete") {
        nargchk(nrhs==1 && nlhs<=1);
        MxObjectRegistry<RegistryBase> reg;
        int id = reg.add(cv::makePtr<RegistryDerived>(), "test object");
        reg.erase(id, "test object");
        reg.erase(id, "test object");
    }
    else if (method == "registry_wrong_type") {
        nargchk(nrhs==1 && nlhs<=1);
        MxObjectRegistry<RegistryBase> reg;
        int id = reg.add(cv::makePtr<RegistryDerived>(), "test object");
        reg.getAs<RegistryOther>(id, "test object");
    }
    else if (method == "registry_replace_empty") {
        nargchk(nrhs==1 && nlhs<=1);
        MxObjectRegistry<RegistryBase> reg;
        int id = reg.add(cv::makePtr<RegistryDerived>(), "test object");
        reg.replace(id, Ptr<RegistryBase>(), "test object");
    }
    else if (method == "boundary_std_exception") {
        nargchk(nrhs==1 && nlhs<=1);
        mexSafeCall([]() {
            throw std::runtime_error("injected std::runtime_error");
        });
    }
    else if (method == "boundary_cv_exception") {
        nargchk(nrhs==1 && nlhs<=1);
        mexSafeCall([]() {
            throw cv::Exception(cv::Error::StsError, "injected cv::Exception",
                "boundary_test", "testMxArray1_.cpp", 1);
        });
    }
    else if (method == "boundary_assert") {
        nargchk(nrhs==1 && nlhs<=1);
        mexSafeCall([]() {
            CV_Assert(false);
        });
    }
    else if (method == "boundary_mex_error") {
        nargchk(nrhs==1 && nlhs<=1);
        mexSafeCall([]() {
            mexErrMsgIdAndTxt("mexopencv:test", "injected mex error");
        });
    }
    else if (method == "boundary_unknown_exception") {
        nargchk(nrhs==1 && nlhs<=1);
        mexSafeCall([]() {
            throw 42;  // non-std exception
        });
    }
    else if (method == "boundary_destructor_unwind") {
        nargchk(nrhs==1 && nlhs<=1);
        boundary_unwound = false;
        mexSafeCall([]() {
            BoundaryUnwindProbe probe;
            throw std::runtime_error("injected unwind");
        });
    }
    else if (method == "boundary_unwind_check") {
        nargchk(nrhs==1 && nlhs<=1);
        CV_Assert(boundary_unwound);
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "boundary_ok") {
        nargchk(nrhs==1 && nlhs<=1);
        mexSafeCall([]() {
            MxArray v(3.14);
            CV_Assert(v.toDouble() == 3.14);
        });
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "checked_int_size") {
        nargchk(nrhs==2 && nlhs<=1);
        int v = checkedIntSize(mwSizeFromDouble(rhs[1].toDouble(), "size"),
            "test size");
        if (nlhs > 0) plhs[0] = MxArray(v);
    }
    else if (method == "checked_size_product") {
        nargchk(nrhs==3 && nlhs<=1);
        mwSize r = checkedSizeProduct(
            mwSizeFromDouble(rhs[1].toDouble(), "factor a"),
            mwSizeFromDouble(rhs[2].toDouble(), "factor b"),
            "test product");
        if (nlhs > 0) plhs[0] = MxArray(static_cast<double>(r));
    }
    else if (method == "checked_channel_count") {
        nargchk(nrhs==2 && nlhs<=1);
        int cn = checkedChannelCount(rhs[1].toInt(), "test channels");
        if (nlhs > 0) plhs[0] = MxArray(cn);
    }
    else if (method == "checked_depth") {
        nargchk(nrhs==2 && nlhs<=1);
        int depth = checkedDepth(rhs[1].toInt(), "test depth");
        if (nlhs > 0) plhs[0] = MxArray(depth);
    }
    else if (method == "toInt_value") {
        nargchk(nrhs==2 && nlhs<=1);
        int x = rhs[1].toInt();
        if (nlhs > 0) plhs[0] = MxArray(x);
    }
    else if (method == "depth_roundtrip_check") {
        nargchk(nrhs==2 && nlhs<=1);
        MxArray in(rhs[1]);
        Mat m(in.toMat());
        MxArray out(m);
        CV_Assert(out.classID() == in.classID());
        Mat back(out.toMat());
        CV_Assert(matEquals(back, m));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_bool_check") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat m(1, 4, CV_Bool);
        bool *p = m.ptr<bool>();
        p[0] = false; p[1] = true; p[2] = true; p[3] = false;
        MxArray arr(m);
        CV_Assert(arr.isLogical());
        Mat back(arr.toMat());
        CV_Assert(back.type() == CV_8U && back.total() == 4);
        const uchar *q = back.ptr<uchar>();
        CV_Assert(q[0] == 0 && q[1] == 1 && q[2] == 1 && q[3] == 0);
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_half_check") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat m(1, 3, CV_16F);
        cv::hfloat *p = m.ptr<cv::hfloat>();
        p[0] = cv::hfloat(1.5f);
        p[1] = cv::hfloat(-2.25f);
        p[2] = cv::hfloat(0.0f);
        MxArray arr(m);
        CV_Assert(arr.isSingle());
        Mat back(arr.toMat());
        CV_Assert(back.type() == CV_32F && back.total() == 3);
        const float *q = back.ptr<float>();
        CV_Assert(q[0] == 1.5f && q[1] == -2.25f && q[2] == 0.0f);
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_2x3_check") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat src(makeTemporaryMat());
        MxArray arr(src);
        Mat back(arr.toMat());
        CV_Assert(matEquals(back, src));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_roi_check") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat src(makeTemporaryRoi());
        CV_Assert(!src.isContinuous());
        MxArray arr(src);
        Mat back(arr.toMat());
        CV_Assert(matEquals(back, src));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_roi_channels_check") {
        nargchk(nrhs==2 && nlhs<=1);
        const int cn = rhs[1].toInt();
        CV_Assert(cn == 3 || cn == 4);
        Mat parent(5, 6, CV_MAKETYPE(CV_8U, cn));
        for (int r = 0; r < parent.rows; r++)
            for (int c = 0; c < parent.cols; c++) {
                uchar *p = parent.ptr<uchar>(r, c);
                for (int k = 0; k < cn; k++)
                    p[k] = static_cast<uchar>(r*10 + c*2 + k);
            }
        Mat src(parent, Rect(2, 1, 4, 3));
        CV_Assert(!src.isContinuous());
        MxArray arr(src);
        Mat back(arr.toMat());
        CV_Assert(matEquals(back, src));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_roi_float_check") {
        nargchk(nrhs==1 && nlhs<=1);
        Mat parent(5, 6, CV_32F);
        for (int r = 0; r < parent.rows; r++)
            for (int c = 0; c < parent.cols; c++)
                parent.at<float>(r, c) = r + c/10.0f;
        Mat src(parent, Rect(2, 1, 4, 3));
        CV_Assert(!src.isContinuous());
        MxArray arr(src);
        Mat back(arr.toMat());
        CV_Assert(matEquals(back, src));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_nd_strided_check") {
        nargchk(nrhs==1 && nlhs<=1);
        int szp[] = {4, 5, 3};
        Mat parent(3, szp, CV_64F);
        double *p = parent.ptr<double>();
        for (size_t i = 0; i < parent.total(); i++)
            p[i] = static_cast<double>(i);
        Range ranges[] = {Range(1,3), Range(2,5), Range(0,2)};
        Mat src(parent(ranges));
        CV_Assert(src.dims == 3 && !src.isContinuous());
        MxArray arr(src);
        Mat back(arr.toMatND());
        CV_Assert(matEquals(back, src));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_temporary_check") {
        nargchk(nrhs==1 && nlhs<=1);
        MxArray arr(makeTemporaryMat());
        Mat src(makeTemporaryMat());
        Mat back(arr.toMat());
        CV_Assert(matEquals(back, src));
        MxArray arr2(makeTemporaryRoi());
        Mat roi(makeTemporaryRoi());
        Mat back2(arr2.toMat());
        CV_Assert(matEquals(back2, roi));
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "roundtrip") {
        // L21: MxArray -> Mat -> MxArray, preserving shape and values.
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        plhs[0] = MxArray(m);
    }
    else if (method == "roundtrip_legacy") {
        // L21/N02: compare against the previous permute-based conversion.
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        plhs[0] = legacyFromMat(m);
    }
    else if (method == "roundtrip_depth") {
        nargchk(nrhs==3 && nlhs<=1);
        const int depth = rhs[2].toInt();
        Mat m(rhs[1].toMat(depth));
        plhs[0] = MxArray(m);
    }
    else if (method == "logical_roundtrip") {
        nargchk(nrhs==2 && nlhs<=1);
        Mat m(rhs[1].toMat());
        plhs[0] = MxArray(m, mxLOGICAL_CLASS);
    }
    else if (method == "dmatch_schema_check") {
        // L15: the scalar DMatch struct must use the DMatch field names and
        // match the field names/values produced for a vector of the same
        // DMatch.
        nargchk(nrhs==1 && nlhs<=1);
        const cv::DMatch m(3, 7, 2, 0.75f);
        const MxArray scalar(m);
        const MxArray vec(std::vector<cv::DMatch>(1, m));
        const char *names[4] = {"queryIdx", "trainIdx", "imgIdx",
                                "distance"};
        CV_Assert(scalar.isStruct() && scalar.numel() == 1);
        CV_Assert(vec.isStruct() && vec.numel() == 1);
        for (int i = 0; i < 4; ++i) {
            CV_Assert(scalar.isField(names[i]));
            CV_Assert(vec.isField(names[i]));
            CV_Assert(scalar.at(names[i]).toDouble() ==
                vec.at(names[i]).toDouble());
        }
        CV_Assert(!scalar.isField("pt"));
        const cv::DMatch back(scalar.toDMatch());
        CV_Assert(back.queryIdx == 3 && back.trainIdx == 7 &&
            back.imgIdx == 2 &&
            std::abs(back.distance - 0.75f) < 1e-6f);
        if (nlhs > 0) plhs[0] = MxArray(true);
    }
    else if (method == "fromMat_roi") {
        // Diagnostic mode for L03: convert a non-contiguous ROI whose rows
        // are interleaved with padding in the parent buffer.
        nargchk(nrhs==1 && nlhs<=1);
        Mat parent(5, 6, CV_64F);
        for (int r = 0; r < parent.rows; r++)
            for (int c = 0; c < parent.cols; c++)
                parent.at<double>(r, c) = r*10 + c;
        Mat roi(parent, Rect(2, 1, 4, 3));  // rows 1..3, cols 2..5
        CV_Assert(!roi.isContinuous());
        if (nlhs > 0) plhs[0] = MxArray(roi);
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error",
            "Unrecognized method %s", method.c_str());
}

// MEX entry-point exception boundary (L06, tests group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
