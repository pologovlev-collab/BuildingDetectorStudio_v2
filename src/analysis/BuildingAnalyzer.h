#pragma once

#include <opencv2/core.hpp>
#include <vector>
#include <string>
#include "Predictor.h"
#include "MaskPostprocessor.h"

struct BuildingCandidate {
    int id = 0;
    std::vector<cv::Point> contour;
    std::vector<cv::Point> polygon;

    cv::Point2d center;

    cv::Rect boundingBox;

    double area = 0.0;
    double perimeter = 0.0;
    double aspectRatio = 0.0;
    double extent = 0.0;
    double compactness = 0.0;
    double solidity = 0.0;
};

struct AnalysisConfig {
    double threshold = 0.5;
    double minArea = 20.0;
    bool useBatchNorm = false;
    InferenceConfig inference;
    MaskMode maskMode = MaskMode::Raw;
};

struct AnalysisResult {
    cv::Mat mask;
    cv::Mat overlay;
    std::vector<BuildingCandidate> buildings;
};

std::vector<BuildingCandidate> extractBuildings(const cv::Mat &mask, double minArea = 20.0);

void exportBuildingsJson(const std::vector<BuildingCandidate> &buildings, const cv::Size &imageSize, const std::string &path);

AnalysisResult analyzeImage(Predictor &predictor, const cv::Mat &image, const AnalysisConfig &config);