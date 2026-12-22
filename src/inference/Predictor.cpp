#include "Predictor.h"
#include "BuildingDataset.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <vector>

namespace {

    constexpr int tileSize = bds::kTileSize;

    float axisWeight(int position) {
        float distance = std::abs(2.0f * position / (tileSize - 1.0f) - 1.0f);
        return 0.1f + 0.9f * (1.0f - distance);
    }

    std::vector<int> generatePositions(int length, int stride) {
        std::vector<int> positions;
        int last = length - tileSize;

        for (int pos = 0; pos < last; pos += stride) {
            positions.push_back(pos);
        }
        positions.push_back(last);
        return positions;
    }
    cv::Mat createWeightWindow() {
        cv::Mat weightWindow(tileSize, tileSize, CV_32FC1);
        for (int i = 0; i < tileSize; i++) {
            for (int j = 0; j < tileSize; j++) {
                weightWindow.at<float>(i, j) = axisWeight(i) * axisWeight(j);
            }
        }
        return weightWindow;
    }

    cv::Mat resizeTo(const cv::Mat &image, cv::Size size) {
        if (image.size() == size)
            return image;
        int method = size.width < image.cols || size.height < image.rows ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::Mat result;
        cv::resize(image, result, size, 0, 0, method);
        return result;
    }
}

InferenceConfig makeProfile(const std::string &name) {
    if (name == "baseline")
        return {.stride = tileSize, .weightBlending = false};

    else if (name == "overlap")
        return {.weightBlending = false};

    else if (name == "weighted")
        return {};

    else if (name == "tta")
        return {.useTTA = true};

    else if (name == "multiscale")
        return {.scales = {0.5, 1.0, 1.5}};

    else if (name == "maximum")
        return {.scales = {0.5, 1.0, 1.5}, .useTTA = true};

    else
        throw std::invalid_argument("Unknown profile: " + name);
}

Predictor::Predictor(const std::string &weightsPath, bool useCuda, bool useBatchNorm)
    : device_(useCuda ? torch::kCUDA : torch::kCPU), model_(useBatchNorm) {

    if (useCuda && !torch::cuda::is_available()) {
        throw std::runtime_error("CUDA is not available");
    }
    torch::load(model_, weightsPath, torch::Device(torch::kCPU));
    model_->to(device_);
    model_->eval();
}

cv::Mat Predictor::predictTile(const cv::Mat &tile) {
    if (tile.empty() || tile.rows != bds::kTileSize || tile.cols != bds::kTileSize || tile.type() != CV_8UC3) {
        throw std::runtime_error("Invalid tile");
    }
    torch::Tensor tensor = imageToTensor(tile).unsqueeze(0).to(device_);
    torch::Tensor logits = model_->forward(tensor);
    torch::Tensor probabilities = torch::sigmoid(logits);

    if (probabilities.sizes() != torch::IntArrayRef({1, 1, bds::kTileSize, bds::kTileSize})) {
        throw std::runtime_error("Unexpected output shape");
    }

    torch::Tensor probabilityTensor = probabilities.squeeze().cpu().contiguous();
    cv::Mat result(tile.rows, tile.cols, CV_32FC1, probabilityTensor.data_ptr<float>());

    return result.clone();
}

cv::Mat Predictor::predictSingleScale(const cv::Mat &image, const InferenceConfig &config) {
    int bottom = std::max(0, tileSize - image.rows);
    int right = std::max(0, tileSize - image.cols);
    if (config.stride > tileSize || config.stride < 1) {
        throw std::runtime_error("Invalid stride");
    }
    torch::NoGradGuard noGrad;
    cv::Mat padded;
    cv::copyMakeBorder(image, padded, 0, bottom, 0, right, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);

    std::vector<int> xPositions = generatePositions(padded.cols, config.stride);
    std::vector<int> yPositions = generatePositions(padded.rows, config.stride);

    cv::Mat weights = config.weightBlending ? createWeightWindow() : cv::Mat::ones(tileSize, tileSize, CV_32FC1);

    cv::Mat probabilitySum = cv::Mat::zeros(padded.size(), CV_32FC1);
    cv::Mat weightSum = cv::Mat::zeros(padded.size(), CV_32FC1);

    for (int y : yPositions) {
        for (int x : xPositions) {

            cv::Rect region(x, y, tileSize, tileSize);
            cv::Mat tile = padded(region);
            cv::Mat predicted = config.useTTA ? predictTileWithTTA(tile) : predictTile(tile);
            probabilitySum(region) += predicted.mul(weights);
            weightSum(region) += weights;
        }
    }
    double minWeight;
    cv::minMaxLoc(weightSum, &minWeight);
    if (minWeight <= 0.0) {
        throw std::runtime_error("Weight sum contains non-positive values");
    }

    cv::divide(probabilitySum, weightSum, probabilitySum);
    return probabilitySum(cv::Rect(0, 0, image.cols, image.rows));
}

cv::Mat Predictor::predictProbabilities(const cv::Mat &image, const InferenceConfig &config) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::runtime_error("Invalid image");
    }
    if (config.scales.empty()) {
        throw std::runtime_error("Scales vector is empty");
    }

    cv::Mat probabilitySum = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);
    for (double scale : config.scales) {

        if (!std::isfinite(scale) || scale < 0.25 || scale > 2.0) {
            throw std::runtime_error("Invalid scale value");
        }

        int width = std::max(1, int(std::round(image.cols * scale)));
        int height = std::max(1, int(std::round(image.rows * scale)));

        cv::Mat scaled = resizeTo(image, {width, height});
        cv::Mat prediction = predictSingleScale(scaled, config);

        probabilitySum += resizeTo(prediction, image.size());
    }

    return probabilitySum / static_cast<float>(config.scales.size());
}

cv::Mat Predictor::predictTileWithTTA(const cv::Mat &tile) {
    cv::Mat sum = predictTile(tile);
    for (int flipCode : {0, 1, -1}) {
        cv::Mat flippedTile;
        cv::flip(tile, flippedTile, flipCode);

        cv::Mat prediction = predictTile(flippedTile);

        cv::flip(prediction, prediction, flipCode);

        sum += prediction;
    }
    return sum / 4.0f;
}
