#include "Predictor.h"
#include "BuildingDataset.h"
#include "Metrics.h"
#include "MaskPostprocessor.h"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Trial {
    double threshold;
    std::string name;
    MaskMode mode;
    std::map<std::string, SegmentationMetrics> metrics;
};

MaskMode parseMode(const std::string &name) {
    if (name == "raw")
        return MaskMode::Raw;

    if (name == "clean")
        return MaskMode::Clean;

    if (name == "component")
        return MaskMode::Component;

    throw std::invalid_argument("Unknown mask mode: " + name);
}

std::vector<Trial> makeTrials(int argc, char* argv[]) {

    std::vector<Trial> trials;

    if (argc == 4 && std::string(argv[1]) == "val") {

        for (int percent = 30; percent <= 70; percent += 5)
            for (std::string mode : {"raw", "clean", "component"})
                trials.push_back({percent / 100.0, mode, parseMode(mode), {}});
    }
    else if (argc == 6 && std::string(argv[1]) == "test") {
        std::string text = argv[4];
        size_t used;

        double threshold = std::stod(text, &used);

        if (used != text.size() || !std::isfinite(threshold) || threshold < 0 || threshold > 1)
            throw std::invalid_argument("Invalid threshold: " + text);
        trials.push_back({threshold, argv[5], parseMode(argv[5]), {}});
    }
    else {
        throw std::invalid_argument("Usage: bds_evaluate val limit profile \n bds_evaluate test limit profile threshold morphology");
    }

    return trials;
}

void printCsv(const std::vector<Trial> &trials, const std::string &profile, const std::string &split) {
    std::cout << "profile,split,source,threshold,morphology,tp,fp,fn,precision,recall,dice,iou\n";

    for (const Trial &trial : trials) {

        for (const auto &[source, m] : trial.metrics) {
            std::cout << profile << ',' << split << ',' << source << ','
                      << trial.threshold << ',' << trial.name << ','
                      << m.tp << ',' << m.fp << ',' << m.fn << ','
                      << m.precision() << ',' << m.recall() << ',' << m.dice() << ',' << m.iou() << '\n';
        }
    }
}

int main(int argc, char* argv[]) {
    try {

        std::vector<Trial> trials = makeTrials(argc, argv);
        std::string split = argv[1], limitText = argv[2], profile = argv[3];
        size_t used;
        int limit = std::stoi(limitText, &used);
        if (limit < 0 || used != limitText.size())
            throw std::invalid_argument("Invalid limit");
        InferenceConfig config = makeProfile(profile);

        const std::filesystem::path root = "data/prepared";

        std::map<std::string, std::vector<TileSample>> groups;

        for (const TileSample &sample : collectReady(root / split))
            groups[sourceName(sample)].push_back(sample);

        bool useCuda = torch::cuda::is_available();

        Predictor predictor("outputs/mixed_v3_dice/unet_best.pt", useCuda, true);
        std::mt19937 rng(42);

        for (auto &[source, group] : groups) {
            std::shuffle(group.begin(), group.end(), rng);

            if (limit > 0 && group.size() > static_cast<size_t>(limit))
                group.resize(limit);
            std::cerr << "Evaluating " << source << ": " << group.size() << " images\n";

            for (const TileSample &sample : group) {
                cv::Mat image = cv::imread(sample.imagePath, cv::IMREAD_COLOR);
                cv::Mat target = cv::imread(sample.maskPath, cv::IMREAD_UNCHANGED);

                if (image.empty() || target.empty())
                    throw std::runtime_error("Cannot load sample: " + sample.imagePath);

                cv::Mat probabilities = predictor.predictProbabilities(image, config);
                double lastThreshold = -1;
                cv::Mat binary;
                for (Trial &trial : trials) {
                    if (trial.threshold != lastThreshold) {
                        binary = createBinaryMask(probabilities, trial.threshold);
                        lastThreshold = trial.threshold;
                    }
                    cv::Mat mask = processMask(binary, trial.mode);
                    SegmentationMetrics metrics = calculateMaskMetrics(target, mask);
                    trial.metrics[source].add(metrics);
                    trial.metrics["ALL"].add(metrics);
                }
            }
            std::cerr << source << " completed\n";
        }
        printCsv(trials, profile, split);
    }
    catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}