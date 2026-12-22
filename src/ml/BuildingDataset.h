#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <filesystem>

namespace bds {
    inline constexpr int kTileSize = 256;
}

struct TileSample {
    std::string maskPath;
    std::string imagePath;
};

torch::Tensor loadImage(const std::string &path);
torch::Tensor loadMask(const std::string &path);
torch::Tensor imageToTensor(const cv::Mat &image);

std::vector<TileSample> collectReady(const std::filesystem::path &split);
std::string sourceName(const TileSample &sample);
