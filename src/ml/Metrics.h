#pragma once
#include <torch/torch.h>
#include <opencv2/core.hpp>

struct SegmentationMetrics {
    int64_t tp = 0;
    int64_t fp = 0;
    int64_t fn = 0;
    double dice() const;
    double iou() const;
    double precision() const;
    double recall() const;

    void add(const SegmentationMetrics &other);
};

SegmentationMetrics calculateMetrics(const torch::Tensor &target, const torch::Tensor &output);

SegmentationMetrics calculateMaskMetrics(const cv::Mat &target, const cv::Mat &prediction);

torch::Tensor segmentationLoss(const torch::Tensor &logits, const torch::Tensor &masks);