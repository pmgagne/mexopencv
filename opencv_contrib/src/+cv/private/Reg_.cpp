/**
 * @file Reg_.cpp
 * @brief mex interface for the cv::reg Map/Mapper family
 * @ingroup reg
 *
 * cv::reg::Mapper::calculate returns a cv::reg::Map and cv::reg::Map::compose
 * takes one, so all map and mapper objects share one object map.
 */
#include "mexopencv.hpp"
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

// Persistent objects
namespace {
int last_id = 0;
map<int,int> type_;                              // 0 map, 1 mapper
map<int,Ptr<Map> > maps_;
map<int,Ptr<Mapper> > mappers_;

string mapTypeName(const Ptr<Map>& m)
{
    if (dynamic_pointer_cast<MapAffine>(m)) return "MapAffine";
    if (dynamic_pointer_cast<MapProjec>(m)) return "MapProjec";
    if (dynamic_pointer_cast<MapShift>(m)) return "MapShift";
    return "Map";
}
}

/**
 * Main entry called from Matlab
 */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    nargchk(nrhs>=2 && nlhs<=1);

    vector<MxArray> rhs(prhs, prhs+nrhs);
    int id = rhs[0].toInt();
    string method(rhs[1].toString());

    // static MapTypeCaster methods
    if (method == "toAffine" || method == "toShift" || method == "toProjec") {
        nargchk(nrhs==3);
        Ptr<Map> src = maps_[rhs[2].toInt()];
        Ptr<Map> dst;
        if (method == "toAffine") dst = MapTypeCaster::toAffine(src);
        else if (method == "toShift") dst = MapTypeCaster::toShift(src);
        else dst = MapTypeCaster::toProjec(src);
        maps_[++last_id] = dst;
        type_[last_id] = 0;
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    if (method == "new") {
        nargchk(nrhs>=3);
        string type(rhs[2].toString());
        if (type == "MapAffine") {
            if (nrhs == 3) maps_[++last_id] = makePtr<MapAffine>();
            else maps_[++last_id] = makePtr<MapAffine>(rhs[3].toMat(), rhs[4].toMat());
            type_[last_id] = 0;
        }
        else if (type == "MapProjec") {
            if (nrhs == 3) maps_[++last_id] = makePtr<MapProjec>();
            else maps_[++last_id] = makePtr<MapProjec>(rhs[3].toMat());
            type_[last_id] = 0;
        }
        else if (type == "MapShift") {
            if (nrhs == 3) maps_[++last_id] = makePtr<MapShift>();
            else maps_[++last_id] = makePtr<MapShift>(rhs[3].toMat());
            type_[last_id] = 0;
        }
        else if (type == "MapperGradEuclid") {
            mappers_[++last_id] = makePtr<MapperGradEuclid>(); type_[last_id] = 1;
        }
        else if (type == "MapperGradAffine") {
            mappers_[++last_id] = makePtr<MapperGradAffine>(); type_[last_id] = 1;
        }
        else if (type == "MapperGradSimilar") {
            mappers_[++last_id] = makePtr<MapperGradSimilar>(); type_[last_id] = 1;
        }
        else if (type == "MapperGradShift") {
            mappers_[++last_id] = makePtr<MapperGradShift>(); type_[last_id] = 1;
        }
        else if (type == "MapperGradProj") {
            mappers_[++last_id] = makePtr<MapperGradProj>(); type_[last_id] = 1;
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized type %s", type.c_str());
        plhs[0] = MxArray(last_id);
        mexLock();
        return;
    }

    if (method == "delete") {
        nargchk(nrhs==2 && nlhs==0);
        int t = type_[id];
        if (t == 0) maps_.erase(id);
        else if (t == 1) mappers_.erase(id);
        type_.erase(id);
        mexUnlock();
        return;
    }

    int t = type_[id];
    if (t == 0) {
        Ptr<Map> obj = maps_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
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
            maps_[++last_id] = obj->inverseMap();
            type_[last_id] = 0;
            plhs[0] = MxArray(last_id);
        }
        else if (method == "compose") {
            nargchk(nrhs==3 && nlhs==0);
            obj->compose(maps_[rhs[2].toInt()]);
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
        Ptr<Mapper> obj = mappers_[id];
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
        if (method == "calculate") {
            nargchk(nrhs>=4 && nrhs<=5 && nlhs<=1);
            Mat img1(rhs[2].toMat()), img2(rhs[3].toMat());
            Ptr<Map> init;
            if (nrhs > 4) init = maps_[rhs[4].toInt()];
            maps_[++last_id] = obj->calculate(img1, img2, init);
            type_[last_id] = 0;
            plhs[0] = MxArray(last_id);
        }
        else if (method == "getMap") {
            nargchk(nrhs==2 && nlhs<=1);
            maps_[++last_id] = obj->getMap();
            type_[last_id] = 0;
            plhs[0] = MxArray(last_id);
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized method %s", method.c_str());
    }
    else
        mexErrMsgIdAndTxt("mexopencv:error", "Object not found id=%d", id);
}
