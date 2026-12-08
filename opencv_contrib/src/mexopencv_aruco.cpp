/** Implementation of mexopencv_aruco.
 * @file mexopencv_aruco.cpp
 * @ingroup aruco
 * @author Amro
 * @date 2016
 */

#include "mexopencv_aruco.hpp"
#include <cstdlib>
using std::vector;
using std::string;
using namespace cv;
using namespace cv::aruco;


// ==================== XXX ====================

DetectorParameters MxArrayToDetectorParameters(const MxArray &s)
{
    DetectorParameters params;
    if (s.isField("adaptiveThreshWinSizeMin"))
        params.adaptiveThreshWinSizeMin = s.at("adaptiveThreshWinSizeMin").toInt();
    if (s.isField("adaptiveThreshWinSizeMax"))
        params.adaptiveThreshWinSizeMax = s.at("adaptiveThreshWinSizeMax").toInt();
    if (s.isField("adaptiveThreshWinSizeStep"))
        params.adaptiveThreshWinSizeStep = s.at("adaptiveThreshWinSizeStep").toInt();
    if (s.isField("adaptiveThreshConstant"))
        params.adaptiveThreshConstant = s.at("adaptiveThreshConstant").toDouble();
    if (s.isField("minMarkerPerimeterRate"))
        params.minMarkerPerimeterRate = s.at("minMarkerPerimeterRate").toDouble();
    if (s.isField("maxMarkerPerimeterRate"))
        params.maxMarkerPerimeterRate = s.at("maxMarkerPerimeterRate").toDouble();
    if (s.isField("polygonalApproxAccuracyRate"))
        params.polygonalApproxAccuracyRate =
            s.at("polygonalApproxAccuracyRate").toDouble();
    if (s.isField("minCornerDistanceRate"))
        params.minCornerDistanceRate = s.at("minCornerDistanceRate").toDouble();
    if (s.isField("minDistanceToBorder"))
        params.minDistanceToBorder = s.at("minDistanceToBorder").toInt();
    if (s.isField("minMarkerDistanceRate"))
        params.minMarkerDistanceRate = s.at("minMarkerDistanceRate").toDouble();
    if (s.isField("minGroupDistance"))
        params.minGroupDistance = s.at("minGroupDistance").toFloat();
    if (s.isField("cornerRefinementMethod"))
        params.cornerRefinementMethod =
            CornerRefineMethodMap[s.at("cornerRefinementMethod").toString()];
    if (s.isField("cornerRefinementWinSize"))
        params.cornerRefinementWinSize = s.at("cornerRefinementWinSize").toInt();
    if (s.isField("relativeCornerRefinmentWinSize"))
        params.relativeCornerRefinmentWinSize =
            s.at("relativeCornerRefinmentWinSize").toFloat();
    if (s.isField("cornerRefinementMaxIterations"))
        params.cornerRefinementMaxIterations =
            s.at("cornerRefinementMaxIterations").toInt();
    if (s.isField("cornerRefinementMinAccuracy"))
        params.cornerRefinementMinAccuracy =
            s.at("cornerRefinementMinAccuracy").toDouble();
    if (s.isField("markerBorderBits"))
        params.markerBorderBits = s.at("markerBorderBits").toInt();
    if (s.isField("perspectiveRemovePixelPerCell"))
        params.perspectiveRemovePixelPerCell =
            s.at("perspectiveRemovePixelPerCell").toInt();
    if (s.isField("perspectiveRemoveIgnoredMarginPerCell"))
        params.perspectiveRemoveIgnoredMarginPerCell =
            s.at("perspectiveRemoveIgnoredMarginPerCell").toDouble();
    if (s.isField("maxErroneousBitsInBorderRate"))
        params.maxErroneousBitsInBorderRate =
            s.at("maxErroneousBitsInBorderRate").toDouble();
    if (s.isField("minOtsuStdDev"))
        params.minOtsuStdDev = s.at("minOtsuStdDev").toDouble();
    if (s.isField("errorCorrectionRate"))
        params.errorCorrectionRate = s.at("errorCorrectionRate").toDouble();
    if (s.isField("aprilTagQuadDecimate"))
        params.aprilTagQuadDecimate = s.at("aprilTagQuadDecimate").toFloat();
    if (s.isField("aprilTagQuadSigma"))
        params.aprilTagQuadSigma = s.at("aprilTagQuadSigma").toFloat();
    if (s.isField("aprilTagMinClusterPixels"))
        params.aprilTagMinClusterPixels = s.at("aprilTagMinClusterPixels").toInt();
    if (s.isField("aprilTagMaxNmaxima"))
        params.aprilTagMaxNmaxima = s.at("aprilTagMaxNmaxima").toInt();
    if (s.isField("aprilTagCriticalRad"))
        params.aprilTagCriticalRad = s.at("aprilTagCriticalRad").toFloat();
    if (s.isField("aprilTagMaxLineFitMse"))
        params.aprilTagMaxLineFitMse = s.at("aprilTagMaxLineFitMse").toFloat();
    if (s.isField("aprilTagMinWhiteBlackDiff"))
        params.aprilTagMinWhiteBlackDiff =
            s.at("aprilTagMinWhiteBlackDiff").toInt();
    if (s.isField("aprilTagDeglitch"))
        params.aprilTagDeglitch = s.at("aprilTagDeglitch").toInt();
    if (s.isField("detectInvertedMarker"))
        params.detectInvertedMarker = s.at("detectInvertedMarker").toBool();
    if (s.isField("useAruco3Detection"))
        params.useAruco3Detection = s.at("useAruco3Detection").toBool();
    if (s.isField("minSideLengthCanonicalImg"))
        params.minSideLengthCanonicalImg =
            s.at("minSideLengthCanonicalImg").toInt();
    if (s.isField("minMarkerLengthRatioOriginalImg"))
        params.minMarkerLengthRatioOriginalImg =
            s.at("minMarkerLengthRatioOriginalImg").toFloat();
    if (s.isField("validBitIdThreshold"))
        params.validBitIdThreshold = s.at("validBitIdThreshold").toFloat();
    return params;
}

Dictionary MxArrayToDictionary(const MxArray &arr)
{
    if (arr.isChar()) {
        string name(arr.toString());
        return getPredefinedDictionary(PredefinedDictionaryMap[name]);
    }
    else if (arr.isStruct()) {
        return Dictionary(
            arr.at("bytesList").toMat(CV_8U),
            arr.at("markerSize").toInt(),
            arr.at("maxCorrectionBits").toInt());
    }
    else {
        vector<MxArray> args(arr.toVector<MxArray>());
        size_t len = args.size();
        nargchk(len>=1);
        string type(args[0].toString());
        if (type == "Predefined") {
            nargchk(len==2);
            string name(args[1].toString());
            return getPredefinedDictionary(PredefinedDictionaryMap[name]);
        }
        else if (type == "Custom") {
            nargchk(len>=3 && (len%2)==1);
            int nMarkers = args[1].toInt();
            int markerSize = args[2].toInt();
            Dictionary baseDictionary;
            int randomSeed = 0;
            for (size_t i=3; i<len; i+=2) {
                string key(args[i].toString());
                if (key == "BaseDictionary")
                    baseDictionary = MxArrayToDictionary(args[i+1]);
                else if (key == "Seed")
                    randomSeed = args[i+1].toInt();
                else
                    mexErrMsgIdAndTxt("mexopencv:error",
                        "Unrecognized option %s", key.c_str());
            }
            return extendDictionary(nMarkers, markerSize, baseDictionary,
                randomSeed);
        }
        else if (type == "Manual") {
            nargchk(len==4);
            Mat bytesList;
            {
                // bytesList(i,:) = getByteListFromBits(bits{i})
                vector<MxArray> bits(args[1].toVector<MxArray>());
                for (vector<MxArray>::const_iterator it = bits.begin(); it != bits.end(); ++it)
                    bytesList.push_back(Dictionary::getByteListFromBits(it->toMat(CV_8U)));
            }
            int markerSize = args[2].toInt();
            int maxcorr = args[3].toInt();
            return Dictionary(bytesList, markerSize, maxcorr);
        }
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized dictionary type %s", type.c_str());
    }
}

Board MxArrayToBoard(const MxArray &arr)
{
    if (arr.isStruct()) {
        vector<vector<Point3f> > objPoints(
            MxArrayToVectorVectorPoint3<float>(arr.at("objPoints")));
        Dictionary dictionary = MxArrayToDictionary(arr.at("dictionary"));
        vector<int> ids(arr.at("ids").toVector<int>());
        return Board(objPoints, dictionary, ids);
    }
    else {
        vector<MxArray> args(arr.toVector<MxArray>());
        nargchk(args.size() >= 1);
        string type(args[0].toString());
        if (type == "Board")
            return create_Board(args.begin() + 1, args.end());
        else if (type == "GridBoard")
            return create_GridBoard(args.begin() + 1, args.end());
        else if (type == "CharucoBoard")
            return create_CharucoBoard(args.begin() + 1, args.end());
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized board type %s", type.c_str());
    }
}

GridBoard MxArrayToGridBoard(const MxArray &arr)
{
    vector<MxArray> args(arr.toVector<MxArray>());
    nargchk(args.size() >= 1);
    string type(args[0].toString());
    if (type != "GridBoard")
        mexErrMsgIdAndTxt("mexopencv:error",
            "Expected a GridBoard, got %s", type.c_str());
    return create_GridBoard(args.begin() + 1, args.end());
}

CharucoBoard MxArrayToCharucoBoard(const MxArray &arr)
{
    vector<MxArray> args(arr.toVector<MxArray>());
    nargchk(args.size() >= 1);
    // Accept both a bare {squaresX, squaresY, squareLength, markerLength,
    // dictionary} cell-array and a prefixed {'CharucoBoard', ...} one.
    if (args[0].isChar()) {
        string type(args[0].toString());
        if (type != "CharucoBoard")
            mexErrMsgIdAndTxt("mexopencv:error",
                "Expected a CharucoBoard, got %s", type.c_str());
        return create_CharucoBoard(args.begin() + 1, args.end());
    }
    return create_CharucoBoard(args.begin(), args.end());
}

MxArray toStruct(const DetectorParameters &params)
{
    const char *fields[] = {"adaptiveThreshWinSizeMin",
        "adaptiveThreshWinSizeMax", "adaptiveThreshWinSizeStep",
        "adaptiveThreshConstant", "minMarkerPerimeterRate",
        "maxMarkerPerimeterRate", "polygonalApproxAccuracyRate",
        "minCornerDistanceRate", "minDistanceToBorder",
        "minMarkerDistanceRate", "minGroupDistance",
        "cornerRefinementMethod",
        "cornerRefinementWinSize", "relativeCornerRefinmentWinSize",
        "cornerRefinementMaxIterations",
        "cornerRefinementMinAccuracy", "markerBorderBits",
        "perspectiveRemovePixelPerCell",
        "perspectiveRemoveIgnoredMarginPerCell",
        "maxErroneousBitsInBorderRate", "minOtsuStdDev",
        "errorCorrectionRate", "aprilTagQuadDecimate", "aprilTagQuadSigma",
        "aprilTagMinClusterPixels", "aprilTagMaxNmaxima",
        "aprilTagCriticalRad", "aprilTagMaxLineFitMse",
        "aprilTagMinWhiteBlackDiff", "aprilTagDeglitch",
        "detectInvertedMarker", "useAruco3Detection",
        "minSideLengthCanonicalImg", "minMarkerLengthRatioOriginalImg",
        "validBitIdThreshold"};
    MxArray s = MxArray::Struct(fields, 35);
    s.set("adaptiveThreshWinSizeMin", params.adaptiveThreshWinSizeMin);
    s.set("adaptiveThreshWinSizeMax", params.adaptiveThreshWinSizeMax);
    s.set("adaptiveThreshWinSizeStep", params.adaptiveThreshWinSizeStep);
    s.set("adaptiveThreshConstant", params.adaptiveThreshConstant);
    s.set("minMarkerPerimeterRate", params.minMarkerPerimeterRate);
    s.set("maxMarkerPerimeterRate", params.maxMarkerPerimeterRate);
    s.set("polygonalApproxAccuracyRate", params.polygonalApproxAccuracyRate);
    s.set("minCornerDistanceRate", params.minCornerDistanceRate);
    s.set("minDistanceToBorder", params.minDistanceToBorder);
    s.set("minMarkerDistanceRate", params.minMarkerDistanceRate);
    s.set("minGroupDistance", params.minGroupDistance);
    s.set("cornerRefinementMethod",
        CornerRefineMethodInvMap[params.cornerRefinementMethod]);
    s.set("cornerRefinementWinSize", params.cornerRefinementWinSize);
    s.set("relativeCornerRefinmentWinSize",
        params.relativeCornerRefinmentWinSize);
    s.set("cornerRefinementMaxIterations", params.cornerRefinementMaxIterations);
    s.set("cornerRefinementMinAccuracy", params.cornerRefinementMinAccuracy);
    s.set("markerBorderBits", params.markerBorderBits);
    s.set("perspectiveRemovePixelPerCell", params.perspectiveRemovePixelPerCell);
    s.set("perspectiveRemoveIgnoredMarginPerCell",
        params.perspectiveRemoveIgnoredMarginPerCell);
    s.set("maxErroneousBitsInBorderRate", params.maxErroneousBitsInBorderRate);
    s.set("minOtsuStdDev", params.minOtsuStdDev);
    s.set("errorCorrectionRate", params.errorCorrectionRate);
    s.set("aprilTagQuadDecimate", params.aprilTagQuadDecimate);
    s.set("aprilTagQuadSigma", params.aprilTagQuadSigma);
    s.set("aprilTagMinClusterPixels", params.aprilTagMinClusterPixels);
    s.set("aprilTagMaxNmaxima", params.aprilTagMaxNmaxima);
    s.set("aprilTagCriticalRad", params.aprilTagCriticalRad);
    s.set("aprilTagMaxLineFitMse", params.aprilTagMaxLineFitMse);
    s.set("aprilTagMinWhiteBlackDiff", params.aprilTagMinWhiteBlackDiff);
    s.set("aprilTagDeglitch", params.aprilTagDeglitch);
    s.set("detectInvertedMarker", params.detectInvertedMarker);
    s.set("useAruco3Detection", params.useAruco3Detection);
    s.set("minSideLengthCanonicalImg", params.minSideLengthCanonicalImg);
    s.set("minMarkerLengthRatioOriginalImg",
        params.minMarkerLengthRatioOriginalImg);
    s.set("validBitIdThreshold", params.validBitIdThreshold);
    return s;
}

MxArray toStruct(const Dictionary &dictionary)
{
    const char *fields[] = {"bytesList", "markerSize", "maxCorrectionBits", "bits"};
    MxArray s = MxArray::Struct(fields, 4);
    s.set("bytesList",         dictionary.bytesList);
    s.set("markerSize",        dictionary.markerSize);
    s.set("maxCorrectionBits", dictionary.maxCorrectionBits);
    {
        vector<Mat> bits;
        for (int i=0; i<dictionary.bytesList.rows; ++i) {
            // bits{i} = getBitsFromByteList(bytesList(i,:))
            // bits{i} is a markerSize-by-markerSize matrix
            bits.push_back(Dictionary::getBitsFromByteList(
                dictionary.bytesList.row(i), dictionary.markerSize));
        }
        s.set("bits", bits);
    }
    return s;
}

MxArray toStruct(const Board &board)
{
    const char *fields[] = {"objPoints", "dictionary", "ids"};
    MxArray s = MxArray::Struct(fields, 3);
    s.set("objPoints",  board.getObjPoints());
    s.set("dictionary", toStruct(board.getDictionary()));
    s.set("ids",        board.getIds());
    return s;
}

MxArray toStruct(const GridBoard &board)
{
    const char *fields[] = {"objPoints", "dictionary", "ids",
        "gridSize", "markerLength", "markerSeparation"};
    MxArray s = MxArray::Struct(fields, 6);
    s.set("objPoints",        board.getObjPoints());
    s.set("dictionary",       toStruct(board.getDictionary()));
    s.set("ids",              board.getIds());
    s.set("gridSize",         board.getGridSize());
    s.set("markerLength",     board.getMarkerLength());
    s.set("markerSeparation", board.getMarkerSeparation());
    return s;
}

MxArray toStruct(const CharucoBoard &board)
{
    const char *fields[] = {"objPoints", "dictionary", "ids",
        "chessboardSize", "squareLength", "markerLength",
        "chessboardCorners", "nearestMarkerIdx", "nearestMarkerCorners"};
    MxArray s = MxArray::Struct(fields, 9);
    s.set("objPoints",            board.getObjPoints());
    s.set("dictionary",           toStruct(board.getDictionary()));
    s.set("ids",                  board.getIds());
    s.set("chessboardSize",       board.getChessboardSize());
    s.set("squareLength",         board.getSquareLength());
    s.set("markerLength",         board.getMarkerLength());
    s.set("chessboardCorners",    board.getChessboardCorners());
    s.set("nearestMarkerIdx",     board.getNearestMarkerIdx());
    s.set("nearestMarkerCorners", board.getNearestMarkerCorners());
    return s;
}


// ==================== XXX ====================

Board create_Board(
    vector<MxArray>::const_iterator first,
    vector<MxArray>::const_iterator last)
{
    ptrdiff_t len = std::distance(first, last);
    nargchk(len==3);
    vector<vector<Point3f> > objPoints(
        MxArrayToVectorVectorPoint3<float>(*first)); ++first;
    Dictionary dictionary = MxArrayToDictionary(*first); ++first;
    vector<int> ids(first->toVector<int>()); ++first;
    return Board(objPoints, dictionary, ids);
}

GridBoard create_GridBoard(
    vector<MxArray>::const_iterator first,
    vector<MxArray>::const_iterator last)
{
    ptrdiff_t len = std::distance(first, last);
    nargchk(len>=5 && (len%2)==1);
    int markersX = first->toInt(); ++first;
    int markersY = first->toInt(); ++first;
    float markerLength = first->toFloat(); ++first;
    float markerSeparation = first->toFloat(); ++first;
    Dictionary dictionary = MxArrayToDictionary(*first); ++first;
    int firstMarker = 0;
    for (; first != last; first += 2) {
        string key(first->toString());
        const MxArray& val = *(first + 1);
        if (key == "FirstMarker")
            firstMarker = val.toInt();
        else
            mexErrMsgIdAndTxt("mexopencv:error",
                "Unrecognized option %s", key.c_str());
    }
    vector<int> ids;
    int nMarkers = markersX * markersY;
    for (int i=0; i<nMarkers; ++i)
        ids.push_back(firstMarker + i);
    return GridBoard(Size(markersX, markersY), markerLength, markerSeparation,
        dictionary, ids);
}

CharucoBoard create_CharucoBoard(
    vector<MxArray>::const_iterator first,
    vector<MxArray>::const_iterator last)
{
    ptrdiff_t len = std::distance(first, last);
    nargchk(len==5);
    int squaresX = first->toInt(); ++first;
    int squaresY = first->toInt(); ++first;
    float squareLength = first->toFloat(); ++first;
    float markerLength = first->toFloat(); ++first;
    Dictionary dictionary = MxArrayToDictionary(*first); ++first;
    return CharucoBoard(Size(squaresX, squaresY), squareLength, markerLength,
        dictionary);
}
