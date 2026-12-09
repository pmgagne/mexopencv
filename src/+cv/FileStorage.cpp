/**
 * @file FileStorage.cpp
 * @brief mex interface for cv::FileStorage
 * @ingroup core
 * @author Kota Yamaguchi
 * @date 2012
 */
#include "mexopencv.hpp"
#include <algorithm>
#include <sstream>
using namespace std;
using namespace cv;

namespace {
/// Marker field used by mexopencv to disambiguate dense N-D and sparse maps.
const char *MexKindField = "mexopencv_kind";

/** Check whether a map has a non-empty field.
 * @param node node to test.
 * @param key field name.
 * @return flag
 */
bool hasField(const FileNode& node, const char* key)
{
    return !node[key].empty();
}

/** Encode an OpenCV element type using the FileStorage `dt` syntax.
 * @param type OpenCV element type, e.g. CV_8UC3.
 * @return data type string, e.g. "3u".
 */
string encodeDt(int type)
{
    char symbol;
    switch (CV_MAT_DEPTH(type)) {
        case CV_8U:  symbol = 'u'; break;
        case CV_8S:  symbol = 'c'; break;
        case CV_16U: symbol = 'w'; break;
        case CV_16S: symbol = 's'; break;
        case CV_32S: symbol = 'i'; break;
        case CV_32F: symbol = 'f'; break;
        case CV_64F: symbol = 'd'; break;
        case CV_16F: symbol = 'h'; break;
        case CV_16BF: symbol = 'H'; break;
        case CV_Bool: symbol = 'b'; break;
        case CV_64U: symbol = 'U'; break;
        case CV_64S: symbol = 'I'; break;
        case CV_32U: symbol = 'n'; break;
        default:
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unsupported depth %d for FileStorage", CV_MAT_DEPTH(type));
    }
    ostringstream ss;
    const int cn = CV_MAT_CN(type);
    if (cn != 1)
        ss << cn;
    ss << symbol;
    return ss.str();
}

/** Write a dense N-D Mat as an `opencv-nd-matrix` map with a kind marker.
 * @param fs FileStorage object.
 * @param name node name (empty inside sequences).
 * @param mat matrix to write.
 */
void writeDenseNd(FileStorage& fs, const string& name, const Mat& mat)
{
    const Mat m = mat.isContinuous() ? mat : mat.clone();
    const string dt(encodeDt(m.type()));
    fs.startWriteStruct(name, FileNode::MAP, "opencv-nd-matrix");
    fs << "sizes" << "[:";
    fs.writeRaw("i", m.size.p, m.dims*sizeof(int));
    fs << "]" << "dt" << dt << "data" << "[:";
    fs.writeRaw(dt, m.ptr(), m.total()*m.elemSize());
    fs << "]" << MexKindField << "nd";
    fs.endWriteStruct();
}

/** Write a SparseMat as an `opencv-sparse-matrix` map with a kind marker.
 * The index/value sequence mirrors OpenCV's own sparse encoder.
 * @param fs FileStorage object.
 * @param name node name (empty inside sequences).
 * @param mat sparse matrix to write.
 */
void writeSparse(FileStorage& fs, const string& name, const SparseMat& mat)
{
    const string dt(encodeDt(mat.type()));
    const int dims = mat.dims();
    fs.startWriteStruct(name, FileNode::MAP, "opencv-sparse-matrix");
    fs << "sizes" << "[:";
    if (dims > 0)
        fs.writeRaw("i", mat.hdr->size, dims*sizeof(int));
    fs << "]" << "dt" << dt << "data" << "[:";

    vector<const SparseMat::Node*> elems;
    elems.reserve(mat.nzcount());
    for (SparseMatConstIterator it = mat.begin(); it != mat.end(); ++it) {
        CV_Assert(it.node() != 0);
        elems.push_back(it.node());
    }
    std::sort(elems.begin(), elems.end(),
        [dims](const SparseMat::Node* a, const SparseMat::Node* b) {
            for (int i = 0; i < dims; ++i)
                if (a->idx[i] != b->idx[i])
                    return a->idx[i] < b->idx[i];
            return false;
        });

    const SparseMat::Node* prev = NULL;
    const size_t esz = mat.elemSize();
    for (size_t i = 0; i < elems.size(); ++i) {
        const SparseMat::Node* node = elems[i];
        int k = 0;
        if (prev) {
            for (; k < dims; ++k)
                if (node->idx[k] != prev->idx[k])
                    break;
            CV_Assert(k < dims);
            if (k < dims - 1)
                fs.write(string(), k - dims + 1);
        }
        for (; k < dims; ++k)
            fs.write(string(), node->idx[k]);
        prev = node;
        const uchar* value = &mat.value<uchar>(node);
        fs.writeRaw(dt, value, esz);
    }
    fs << "]" << MexKindField << "sparse";
    fs.endWriteStruct();
}

/** Test for the unambiguous OpenCV 2-D matrix layout.
 * @param node node to test.
 * @return flag
 */
bool isMatrixMap(const FileNode& node)
{
    return node.isMap() && hasField(node, "rows") && hasField(node, "cols") &&
        hasField(node, "dt") && hasField(node, "data");
}

/** Test for the `sizes`/`dt`/`data` layout shared by N-D dense and sparse.
 * @param node node to test.
 * @return flag
 */
bool isSizedMap(const FileNode& node)
{
    return node.isMap() && hasField(node, "sizes") && hasField(node, "dt") &&
        hasField(node, "data");
}

/** Read a numeric map into an MxArray.
 *
 * A `mexopencv_kind` marker written by mexopencv takes precedence. Maps
 * without a marker (written by other OpenCV clients) fall back to trying the
 * dense N-D reader first, then the sparse reader. This keeps foreign files
 * readable without ever confusing a mexopencv-marked sparse matrix for dense.
 *
 * @param node node to read.
 * @param[out] out decoded array.
 * @return true if the node was a recognized numeric map, false if the caller
 *    should treat it as a generic struct map.
 */
bool readNumericMap(const FileNode& node, MxArray& out)
{
    if (isMatrixMap(node)) {
        Mat m;
        node >> m;
        out = MxArray(m);
        return true;
    }
    if (!isSizedMap(node))
        return false;

    string kind;
    FileNode kn = node[MexKindField];
    if (!kn.empty() && kn.isString())
        kind = static_cast<string>(kn);

    if (kind == "sparse") {
        SparseMat m;
        node >> m;
        out = MxArray(m);
        return true;
    }
    if (kind == "nd" || kind == "matrix") {
        Mat m;
        node >> m;
        out = MxArray(m);
        return true;
    }
    if (!kind.empty())
        return false;

    // Unmarked map: dense N-D data has exactly total*channels raw entries.
    // Try the dense reader first and fall back to the sparse reader.
    try {
        Mat m;
        node >> m;
        out = MxArray(m);
        return true;
    }
    catch (const cv::Exception&) {
    }
    try {
        SparseMat m;
        node >> m;
        out = MxArray(m);
        return true;
    }
    catch (const cv::Exception&) {
    }
    return false;
}

/** Recursive function to output to a file storage
 * @param fs FileStorage object
 * @param x MxArray to be read
 * @param node FileNode to read
 */
void read(FileStorage& fs, MxArray& x, const FileNode& node)
{
    if (node.type() == FileNode::SEQ) {
        size_t n = node.size();
        vector<MxArray> v(n, MxArray(static_cast<mxArray*>(NULL)));
        for (size_t i=0; i<n; ++i) {
            const FileNode& elem = node[i];
            switch (elem.type()) {
                case FileNode::INT:
                    v[i] = MxArray(static_cast<int>(elem));
                    break;
                case FileNode::REAL:
                    v[i] = MxArray(static_cast<double>(elem));
                    break;
                case FileNode::STR:
                    v[i] = MxArray(static_cast<string>(elem));
                    break;
                case FileNode::SEQ: {
                    MxArray y(static_cast<mxArray*>(NULL));
                    read(fs, y, elem);
                    v[i] = y;
                    break;
                }
                case FileNode::MAP: {
                    MxArray y(static_cast<mxArray*>(NULL));
                    if (readNumericMap(elem, y))
                        v[i] = y;
                    else {
                        y = MxArray::Struct();
                        read(fs, y, elem);
                        v[i] = y;
                    }
                    break;
                }
            }
        }
        x = MxArray(v);
    }
    else if (node.type() == FileNode::MAP) {
        int i = 1;
        for (FileNodeIterator it = node.begin(); it != node.end(); ++it) {
            const FileNode& elem = (*it);
            string name(elem.name());
            if (name.empty()) {
                //HACK: create a unique field name for the current struct
                ostringstream ss;
                ss << "x" << (i++);
                name = ss.str();
            }
            switch (elem.type()) {
                case FileNode::INT:
                    x.set(name, static_cast<int>(elem));
                    break;
                case FileNode::REAL:
                    x.set(name, static_cast<double>(elem));
                    break;
                case FileNode::STR:
                    x.set(name, static_cast<string>(elem));
                    break;
                case FileNode::SEQ: {
                    MxArray y(static_cast<mxArray*>(NULL));
                    read(fs, y, elem);
                    x.set(name, y);
                    break;
                }
                case FileNode::MAP: {
                    MxArray y(static_cast<mxArray*>(NULL));
                    if (readNumericMap(elem, y))
                        x.set(name, y);
                    else {
                        y = MxArray::Struct();
                        read(fs, y, elem);
                        x.set(name, y);
                    }
                    break;
                }
            }
        }
    }
}

void write(FileStorage& fs, const MxArray& x, const string& name,
    bool root=false);

/** Write a struct array.
 * @param fs FileStorage object.
 * @param x scalar or array struct.
 * @param name node name (empty at the root or inside sequences).
 * @param root whether the fields are written directly at the root map.
 */
void writeStruct(FileStorage& fs, const MxArray& x, const string& name,
    bool root)
{
    const mwSize n = x.numel();
    const vector<string> fields(x.fieldnames());

    if (root && n == 1) {
        for (vector<string>::const_iterator it = fields.begin();
             it != fields.end(); ++it)
            write(fs, MxArray(x.at(*it, 0)), *it, false);
        return;
    }
    if (n == 1) {
        fs.startWriteStruct(name, FileNode::MAP);
        for (vector<string>::const_iterator it = fields.begin();
             it != fields.end(); ++it)
            write(fs, MxArray(x.at(*it, 0)), *it, false);
        fs.endWriteStruct();
        return;
    }

    fs.startWriteStruct(root ? string() : name, FileNode::SEQ);
    for (mwIndex i=0; i<n; ++i) {
        fs.startWriteStruct(string(), FileNode::MAP);
        for (vector<string>::const_iterator it = fields.begin();
             it != fields.end(); ++it)
            write(fs, MxArray(x.at(*it, i)), *it, false);
        fs.endWriteStruct();
    }
    fs.endWriteStruct();
}

/** Recursive function to output to a file storage
 * @param fs FileStorage object
 * @param x MxArray to be written
 * @param name node name (empty at the root or inside sequences)
 * @param root Flag indicating the root node
 */
void write(FileStorage& fs, const MxArray& x, const string& name, bool root)
{
    mxClassID classid = x.classID();
    switch (classid) {
        case mxUNKNOWN_CLASS:
        case mxFUNCTION_CLASS:
            mexErrMsgIdAndTxt("mexopencv:error", "Invalid MxArray");
            break;
        case mxSTRUCT_CLASS:
            writeStruct(fs, x, name, root);
            break;
        case mxCELL_CLASS: {
            vector<MxArray> arr(x.toVector<MxArray>());
            fs.startWriteStruct(name, FileNode::SEQ);
            for (vector<MxArray>::const_iterator it = arr.begin();
                 it != arr.end(); ++it)
                write(fs, *it, string(), false);
            fs.endWriteStruct();
            break;
        }
        case mxCHAR_CLASS:
            fs.write(name, x.toString());
            break;
        default:  // x.isNumeric() or x.isLogical()
            if (x.numel() == 1) {
                switch (classid) {
                    case mxDOUBLE_CLASS:
                        fs.write(name, x.toDouble());
                        break;
                    case mxSINGLE_CLASS:
                        fs.write(name, x.toFloat());
                        break;
                    default:
                        fs.write(name, x.toInt());
                        break;
                }
            }
            else if (x.isSparse())
                writeSparse(fs, name, x.toSparseMat());
            else {
                Mat m(x.toMat());
                // 2-D and empty matrices use the unambiguous opencv-matrix
                // layout; only dense N-D needs the disambiguating marker.
                if (m.dims == 2 || m.empty())
                    fs.write(name, m);
                else
                    writeDenseNd(fs, name, m);
            }
    }
}
}  // anonymous namespace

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
    nargchk(nrhs>=1 && nlhs<=2);

    // Argument vector
    vector<MxArray> rhs(prhs, prhs+nrhs);

    string filename(rhs[0].toString());
    if (nrhs == 1) {
        // Read
        FileStorage fs(filename, FileStorage::READ +
            ((nlhs > 1) ? FileStorage::MEMORY : 0));
        if (!fs.isOpened())
            mexErrMsgIdAndTxt("mexopencv:error", "Failed to open file");
        FileNode fn(fs.root());
        if (fn.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Failed to get node");
        MxArray s = MxArray::Struct();
        read(fs, s, fn);
        plhs[0] = s;
        if (nlhs > 1)
            plhs[1] = MxArray(true);  // dummy output
    }
    else {
        // Write
        nargchk(nrhs>=2 && nlhs<=1);
        FileStorage fs(filename, FileStorage::WRITE +
            ((nlhs > 0) ? FileStorage::MEMORY : 0));
        if (!fs.isOpened())
            mexErrMsgIdAndTxt("mexopencv:error", "Failed to open file");
        if (nrhs==2 && rhs[1].isStruct() && rhs[1].numel()==1) {
            // Write a scalar struct at the root
            write(fs, rhs[1], string(), true);
        }
        else {
            // Create a temporary scalar struct and write
            string nodeName(FileStorage::getDefaultObjectName(filename));
            MxArray s = MxArray::Struct();
            if (nrhs == 2)
                s.set(nodeName, rhs[1].clone());
            else {
                MxArray cell = MxArray::Cell(nrhs-1);
                for (int i=0; i<nrhs-1; ++i)
                    cell.set(i, rhs[i+1].clone());
                s.set(nodeName, cell);
            }
            write(fs, s, string(), true);
            s.destroy();
        }
        if (nlhs > 0)
            plhs[0] = MxArray(fs.releaseAndGetString());
    }
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}