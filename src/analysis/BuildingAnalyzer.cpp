#include "BuildingAnalyzer.h"
#include "Predictor.h"
#include <numbers>
#include <algorithm>
#include <utility>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cmath>

namespace {
    void measureBuilding(BuildingCandidate &building) {
        const std::vector<cv::Point> &contour = building.contour;
        building.perimeter = cv::arcLength(contour, true);
        building.boundingBox = cv::boundingRect(contour);
        const cv::Rect &bbox = building.boundingBox;
        building.aspectRatio = static_cast<double>(bbox.width) / bbox.height;
        building.compactness = 4.0 * std::numbers::pi * building.area / (building.perimeter * building.perimeter);
        building.extent = building.area / (static_cast<double>(bbox.width) * bbox.height);

        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        double hullArea = cv::contourArea(hull);

        if (hullArea > 0.0) {
            building.solidity = building.area / hullArea;
        }

        cv::Moments moments = cv::moments(contour);
        if (std::abs(moments.m00) > 1e-9) {
            building.center = {moments.m10 / moments.m00, moments.m01 / moments.m00};
        }
        else {
            building.center.x = bbox.x + bbox.width / 2.0;
            building.center.y = bbox.y + bbox.height / 2.0;
        }
    }

    void simplifyContour(BuildingCandidate &building) {
        const std::vector<cv::Point> &contour = building.contour;
        double epsilon = std::min(0.01 * building.perimeter, 5.0);

        cv::approxPolyDP(contour, building.polygon, epsilon, true);
        if (building.polygon.size() < 3 || cv::contourArea(building.polygon) <= 0.0) {
            building.polygon = contour;
        }
    }
}

std::vector<BuildingCandidate> extractBuildings(const cv::Mat &mask, double minArea) {
    if (!std::isfinite(minArea) || minArea < 0.0) {
        throw std::invalid_argument("minArea must be a non-negative finite value.");
    }
    if (mask.empty() || mask.type() != CV_8UC1) {
        throw std::invalid_argument("Input mask must be a non-empty single-channel 8-bit image.");
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<BuildingCandidate> buildings;
    for (std::vector<cv::Point> &contour : contours) {
        double area = cv::contourArea(contour);
        if (area <= 0.0 || area < minArea)
            continue;

        BuildingCandidate building;
        building.id = static_cast<int>(buildings.size()) + 1;
        building.area = area;
        building.contour = std::move(contour);
        measureBuilding(building);
        simplifyContour(building);
        buildings.push_back(std::move(building));
    }
    return buildings;
}

AnalysisResult analyzeImage(Predictor &predictor, const cv::Mat &image, const AnalysisConfig &config) {
    AnalysisResult result;
    cv::Mat probabilities = predictor.predictProbabilities(image, config.inference);

    cv::Mat mask = createBinaryMask(probabilities, config.threshold);
    cv::Mat processed = processMask(mask, config.maskMode);

    result.buildings = extractBuildings(processed, config.minArea);
    for (const BuildingCandidate &building : result.buildings) {
        cv::floodFill(processed, building.contour.front(), cv::Scalar(128), nullptr, {}, {}, 8);
    }

    cv::compare(processed, cv::Scalar(128), result.mask, cv::CMP_EQ);

    result.overlay = image.clone();
    result.overlay.setTo(cv::Scalar(0, 255, 0), result.mask);

    cv::addWeighted(image, 0.65, result.overlay, 0.35, 0.0, result.overlay);

    for (const BuildingCandidate &building : result.buildings) {
        cv::polylines(result.overlay, building.polygon, true, cv::Scalar(0, 0, 255), 2);
    }

    return result;
}