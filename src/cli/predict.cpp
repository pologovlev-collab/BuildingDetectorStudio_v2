#include "Predictor.h"
#include "BuildingDataset.h"
#include "BuildingAnalyzer.h"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

bool choice(const std::string &value, const std::string &yes, const std::string &no) {
    if (value == yes)
        return true;
    if (value == no)
        return false;
    throw std::invalid_argument("Expected " + yes + " or " + no + ", got " + value);
}

AnalysisConfig readSettings(int argc, char* argv[]) {
    AnalysisConfig config;
    InferenceConfig &inference = config.inference;
    if (argc > 4)
        config.useBatchNorm = choice(argv[4], "bn", "no-bn");
    if (argc > 5) {
        std::string value = argv[5];
        if (value.find_first_not_of("0123456789") != std::string::npos) {
            if (argc != 6) {
                throw std::invalid_argument("Extra profile arguments");
            }
            config.inference = makeProfile(value);
            return config;
        } else {
            inference.stride = std::stoi(value);
            if (inference.stride < 1 || inference.stride > bds::kTileSize)
                throw std::invalid_argument("Invalid stride");
        }
    }
    if (argc > 6)
        inference.weightBlending = choice(argv[6], "weighted", "uniform");
    if (argc > 7 && choice(argv[7], "multi", "single"))
        inference.scales = {0.5, 1.0, 1.5};
    if (argc > 8)
        inference.useTTA = choice(argv[8], "tta", "plain");
    if (argc > 9 && choice(argv[9], "clean", "raw"))
        config.maskMode = MaskMode::Clean;
    return config;
}

void saveImage(const fs::path &path, const cv::Mat &image) {
    if (!cv::imwrite(path.string(), image))
        throw std::runtime_error("Cannot save image: " + path.string());
}

void savePrediction(const cv::Mat &image, const AnalysisResult &result) {
    const fs::path dir = "outputs/predictions";
    fs::create_directories(dir);
    saveImage(dir / "mask.png", result.mask);
    saveImage(dir / "overlay.png", result.overlay);
    saveImage(dir / "original.png", image);
    exportBuildingsJson(result.buildings, image.size(), (dir / "buildings.json").string());
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 3 || argc > 10)
            throw std::invalid_argument("Usage: bds_predict weights image [cpu|cuda] [bn|no-bn] [stride|profile] [weighted|uniform] [single|multi] [plain|tta] [raw|clean]");

        bool useCuda = argc > 3 && choice(argv[3], "cuda", "cpu");
        AnalysisConfig config = readSettings(argc, argv);

        cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Cannot load image: " + std::string(argv[2]));

        Predictor predictor(argv[1], useCuda, config.useBatchNorm);
        AnalysisResult result = analyzeImage(predictor, image, config);
        savePrediction(image, result);

        std::cout << "Image size: " << image.cols << "x" << image.rows << '\n'
                  << "Device: " << (useCuda ? "cuda" : "cpu") << '\n'
                  << "Buildings found: " << result.buildings.size() << '\n'
                  << "Analysis completed successfully\n";
    }
    catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
