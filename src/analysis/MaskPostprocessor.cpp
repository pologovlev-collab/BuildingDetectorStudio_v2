#include "MaskPostprocessor.h"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cmath>
#include <vector>

namespace {
    constexpr int minComponentPixels = 20;

    cv::Mat removeSmallComponents(const cv::Mat &mask, int minPixels) {
        cv::Mat labels, stats, centroids;
        int numLabels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
        std::vector<unsigned char> keep(numLabels, 0);

        cv::Mat resultMask(mask.size(), mask.type());
        for (int label = 1; label < numLabels; label++) {
            int area = stats.at<int>(label, cv::CC_STAT_AREA);
            if (area >= minPixels) {
                keep[label] = 255;
            }
        }
        for (int y = 0; y < labels.rows; y++) {
            for (int x = 0; x < labels.cols; x++) {
                int label = labels.at<int>(y, x);
                resultMask.at<unsigned char>(y, x) = keep[label];
            }
        }
        return resultMask;
    }
}

void validMask(const cv::Mat &mask) {
    if (mask.empty()) {
        throw std::invalid_argument("Input mask is empty.");
    }
    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Input mask must be a single-channel 8-bit image.");
    }

    cv::Mat invalidMask;
    cv::inRange(mask, 1, 254, invalidMask);

    if (cv::countNonZero(invalidMask) > 0) {
        throw std::invalid_argument("Input mask must contain only 0 and 255 values.");
    }
}

cv::Mat createBinaryMask(const cv::Mat &probabilities, double threshold) {

    if (!std::isfinite(threshold) || threshold < 0.0 || threshold > 1.0) {
        throw std::invalid_argument("Invalid threshold");
    }
    if (probabilities.empty() || probabilities.type() != CV_32FC1) {
        throw std::invalid_argument("Probabilities must be a non-empty single-channel 32-bit float image.");
    }
    if (!cv::checkRange(probabilities, true, nullptr, -0.000001, 1.000001)) {
        throw std::invalid_argument("Invalid probabilities");
    }

    cv::Mat result;

    cv::compare(probabilities, cv::Scalar(threshold), result, cv::CMP_GT);
    return result;
}

cv::Mat processMask(const cv::Mat &mask, MaskMode mode) {
    if (mode == MaskMode::Raw)
        return mask;

    if (mode == MaskMode::Component)
        return removeSmallComponents(mask, minComponentPixels);

    if (mode == MaskMode::Clean) {
        cv::Mat result;
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(mask, result, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(result, result, cv::MORPH_CLOSE, kernel);
        return result;
    }
    throw std::invalid_argument("Unknown mask mode");
}