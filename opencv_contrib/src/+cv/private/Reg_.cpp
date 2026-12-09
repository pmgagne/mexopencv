/**
 * @file Reg_.cpp
 * @brief mex interface for the cv::reg Map/Mapper family
 * @ingroup reg
 *
 * cv::reg::Mapper::calculate returns a cv::reg::Map and cv::reg::Map::compose
 * takes one, so all map and mapper objects share one object map.
 */
#include "mexopencv.hpp"
#include "MxObjectRegistry.hpp"
#include "opencv2/reg/map.hpp"
#include "opencv2/reg/mapaffine.hpp"
#include "opencv2/reg/mapprojec.hpp"
#include "opencv2/reg/mapshift.hpp"
#include "opencv2/reg/mapper.hpp"
#include "opencv2/reg/mappergradeuclid.hpp"
#include "opencv2/reg/mappergradaffine.hpp"
#include "opencv2/reg/mappergradsimilar.hpp"
#include "opencv2/reg/mappergradshift.hpp"
#include "opencv2/reg/mappergradproj.hpp"
#include "opencv2/reg/mapperpyramid.hpp"
using namespace std;
using namespace cv;
using namespace cv::reg;

// Persistent objects (shared id space, type tags: 0 map, 1 mapper)
namespace {
MxMultiObjectRegistry obj_;

string mapTypeName(const Ptr<Map>& m)
{
    if (dynamic_pointer_cast<MapAffine>(m)) return "MapAffine";
    if (dynamic_pointer_cast<MapProjec>(m)) return "MapProjec";
    if (dynamic_pointer_cast<MapShift>(m)) return "MapShift";
    return "Map";
}

/** Validate a dense 2-D vector of exactly n elements. */
void validateVectorLength(const MxArray& arr, mwSize n, const char *name)
{
    validateDenseReal(arr, name);
    if (arr.ndims() != 2 || arr.numel() != n)
        mexErrMsgIdAndTxt("mexopencv:error",
            "%s must be a %d-element vector", name, static_cast<int>(n));
}
}

/**
 * Main entry called from Matlab
 */
static void mexFunctionImpl(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=1);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // static MapTypeCaster methods
    if (method == "toAffine" || method == "toShift" || method == "toProjec") {
        nargchk(nrhs==3);
        Ptr<Map> src = obj_.get<Map>(rhs[2].toInt(), 0, "Map");
        Ptr<Map> dst;
        if (method == "toAffine") dst = MapTypeCaster::toAffine(src);
        else if (method == "toShift") dst = MapTypeCaster::toShift(src);
        else dst = MapTypeCaster::toProjec(src);
        int new_id = obj_.add(0, dst, "Map");
        plhs[0] = MxArray(new_id);
        return;
    }

    if (method == "new") {
        nargchk(nrhs>=3);
        string type(rhs[2].toString());
        int new_id = 0;
        if (type == "MapAffine") {
            // default: id, method, type ; full: + linTr(2x2), shift(2x1)
            nargchk(nrhs==3 || nrhs==5);
            if (nrhs == 3)
                new_id = obj_.add(0, makePtr<MapAffine>(), "Map");
            else {
                validateMatrixShape(rhs[3], 2, 2, "LinTr");
                validateVectorLength(rhs[4], 2, "Shift");
                new_id = obj_.add(0, makePtr<MapAffine>(
                    rhs[3].toMat(), rhs[4].toMat()), "Map");
            }
        }
        else if (type == "MapProjec") {
            // default: id, method, type ; full: + projTr(3x3)
            nargchk(nrhs==3 || nrhs==4);
            if (nrhs == 3)
                new_id = obj_.add(0, makePtr<MapProjec>(), "Map");
            else {
                validateMatrixShape(rhs[3], 3, 3, "ProjTr");
                new_id = obj_.add(0, makePtr<MapProjec>(rhs[3].toMat()),
                    "Map");
            }
        }
        else if (type == "MapShift") {
            // default: id, method, type ; full: + shift(2x1)
            nargchk(nrhs==3 || nrhs==4);
            if (nrhs == 3)
                new_id = obj_.add(0, makePtr<MapShift>(), "Map");
            else {
                validateVectorLength(rhs[3], 2, "Shift");
                new_id = obj_.add(0, makePtr<MapShift>(rhs[3].toMat()),
                    "Map");
            }
        }
        else if (type == "MapperGradEuclid") {
            nargchk(nrhs==3);
            new_id = obj_.add(1, makePtr<MapperGradEuclid>(), "Mapper");
        }
        else if (type == "MapperGradAffine") {
            nargchk(nrhs==3);
            new_id = obj_.add(1, makePtr<MapperGradAffine>(), "Mapper");
        }
        else if (type == "MapperGradSimilar") {
            nargchk(nrhs==3);
            new_id = obj_.add(1, makePtr<MapperGradSimilar>(), "Mapper");
        }
        else if (type == "MapperGradShift") {
            nargchk(nrhs==3);
            new_id = obj_.add(1, makePtr<MapperGradShift>(), "Mapper");
        }
        else if (type == "MapperGradProj") {
            nargchk(nrhs==3);
            new_id = obj_.add(1, makePtr<MapperGradProj>(), "Mapper");
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized type %s", type.c_str());
        plhs[0] = MxArray(new_id);
        return;
    }

    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        obj_.erase(id, "Object");
        return;
    }

    int t = obj_.typeOf(id);
    if (t == 0) {
        Ptr<Map> obj = obj_.get<Map>(id, 0, "Map");
        if (method == "warp") {
            nargchk(nrhs==3 && nlhs<=1);
            Mat img1(rhs[2].toMat()), img2;
            obj->warp(img1, img2);
            plhs[0] = MxArray(img2);
        }
        else if (method == "inverseWarp") {
            nargchk(nrhs==3 && nlhs<=1);
            Mat img1(rhs[2].toMat()), img2;
            obj->inverseWarp(img1, img2);
            plhs[0] = MxArray(img2);
        }
        else if (method == "inverseMap") {
            nargchk(nrhs==2 && nlhs<=1);
            int new_id = obj_.add(0, obj->inverseMap(), "Map");
            plhs[0] = MxArray(new_id);
        }
        else if (method == "compose") {
            nargchk(nrhs==3 && nlhs==0);
            obj->compose(obj_.get<Map>(rhs[2].toInt(), 0, "Map"));
        }
        else if (method == "scale") {
            nargchk(nrhs==3 && nlhs==0);
            obj->scale(rhs[2].toDouble());
        }
        else if (method == "getTypeName") {
            nargchk(nrhs==2 && nlhs<=1);
            plhs[0] = MxArray(mapTypeName(obj));
        }
        else if (method == "getLinTr") {
            nargchk(nrhs==2 && nlhs<=1);
            Ptr<MapAffine> a = dynamic_pointer_cast<MapAffine>(obj);
            if (a.empty())
                mexErrMsgIdAndTxt("mexopencv:error", "Map is not a MapAffine");
            Mat m;
            a->getLinTr(m);
            plhs[0] = MxArray(m);
        }
        else if (method == "getShift") {
            nargchk(nrhs==2 && nlhs<=1);
            Mat m;
            if (Ptr<MapAffine> a = dynamic_pointer_cast<MapAffine>(obj))
                a->getShift(m);
            else if (Ptr<MapShift> s = dynamic_pointer_cast<MapShift>(obj))
                s->getShift(m);
            else
                mexErrMsgIdAndTxt("mexopencv:error", "Map has no shift");
            plhs[0] = MxArray(m);
        }
        else if (method == "getProjTr") {
            nargchk(nrhs==2 && nlhs<=1);
            Ptr<MapProjec> p = dynamic_pointer_cast<MapProjec>(obj);
            if (p.empty())
                mexErrMsgIdAndTxt("mexopencv:error", "Map is not a MapProjec");
            Mat m;
            p->getProjTr(m);
            plhs[0] = MxArray(m);
        }
        else if (method == "normalize") {
            nargchk(nrhs==2 && nlhs==0);
            Ptr<MapProjec> p = dynamic_pointer_cast<MapProjec>(obj);
            if (p.empty())
                mexErrMsgIdAndTxt("mexopencv:error", "Map is not a MapProjec");
            p->normalize();
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else if (t == 1) {
        Ptr<Mapper> obj = obj_.get<Mapper>(id, 1, "Mapper");
        if (method == "calculate") {
            nargchk(nrhs>=4 && nrhs<=5 && nlhs<=1);
            Mat img1(rhs[2].toMat()), img2(rhs[3].toMat());
            Ptr<Map> init;
            if (nrhs > 4)
                init = obj_.get<Map>(rhs[4].toInt(), 0, "Map");
            int new_id = obj_.add(0, obj->calculate(img1, img2, init),
                "Map");
            plhs[0] = MxArray(new_id);
        }
        else if (method == "getMap") {
            nargchk(nrhs==2 && nlhs<=1);
            int new_id = obj_.add(0, obj->getMap(), "Map");
            plhs[0] = MxArray(new_id);
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
}

// MEX entry-point exception boundary (L06, core functions group).
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mexSafeCall([&]() { mexFunctionImpl(nlhs, plhs, nrhs, prhs); });
}
