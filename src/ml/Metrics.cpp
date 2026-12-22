#include <torch/torch.h>
#include "MaskPostprocessor.h"
#include "Metrics.h"
#include <opencv2/core.hpp>
#include <cmath>

namespace {
    double divide(double numerator, double denominator) {
        if (denominator == 0)
            return NAN;

        return numerator / denominator;
    }
}

SegmentationMetrics calculateMetrics(const torch::Tensor &target, const torch::Tensor &output) {
    if (target.sizes() != output.sizes()) {
        throw std::runtime_error("Target and output tensors must have the same shape.");
    }
    torch::Tensor probabilities = torch::sigmoid(output);

    torch::Tensor prediction = probabilities > 0.5;
    torch::Tensor truth = target >= 0.5;

    int64_t tp = (prediction & truth).sum().item<int64_t>();
    int64_t fp = (prediction & ~truth).sum().item<int64_t>();
    int64_t fn = (~prediction & truth).sum().item<int64_t>();

    return {tp, fp, fn};
}

double SegmentationMetrics::dice() const {
    return divide(2.0 * tp, 2.0 * tp + fp + fn);
}

double SegmentationMetrics::iou() const {
    return divide(tp, tp + fp + fn);
}

double SegmentationMetrics::precision() const {
    return divide(tp, tp + fp);
}

double SegmentationMetrics::recall() const {
    return divide(tp, tp + fn);
}

SegmentationMetrics calculateMaskMetrics(const cv::Mat &target, const cv::Mat &prediction) {
    if (target.size() != prediction.size()) {
        throw std::runtime_error("Target and prediction masks must have the same size.");
    }
    validMask(target);
    validMask(prediction);
    SegmentationMetrics metrics;

    cv::Mat intersection;
    cv::bitwise_and(target, prediction, intersection);
    metrics.tp = cv::countNonZero(intersection);
    metrics.fp = cv::countNonZero(prediction) - metrics.tp;
    metrics.fn = cv::countNonZero(target) - metrics.tp;
    return metrics;
}

void SegmentationMetrics::add(const SegmentationMetrics &other) {
    tp += other.tp;
    fp += other.fp;
    fn += other.fn;
}

torch::Tensor segmentationLoss(const torch::Tensor &logits, const torch::Tensor &masks) {
    torch::Tensor bce = torch::nn::functional::binary_cross_entropy_with_logits(logits, masks);
    torch::Tensor probabilities = torch::sigmoid(logits);
    torch::Tensor intersection = (probabilities * masks).sum();
    const double smooth = 1.0;
    torch::Tensor dice = (2.0 * intersection + smooth) / (probabilities.sum() + masks.sum() + smooth);
    return 0.5 * bce + 0.5 * (1.0 - dice);
}