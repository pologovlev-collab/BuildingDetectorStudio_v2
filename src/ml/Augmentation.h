#pragma once

#include <torch/torch.h>
#include <random>

struct AugmentationConfig {
    double flip = 0.5;

    double originalProbability = 0.2;
    double rotation = 0.5;
    double scale = 0.4;

    double brightness = 0.3;
    double contrast = 0.3;
    double saturation = 0.2;
    double noise = 0.15;
    double blur = 0.2;
};

void augmentSample(torch::Tensor &image, torch::Tensor &mask, const AugmentationConfig &config, std::mt19937 &rng);
