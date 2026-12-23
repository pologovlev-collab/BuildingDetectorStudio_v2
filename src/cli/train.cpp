#include "Trainer.h"
#include <algorithm>
#include <iostream>
#include <map>
#include <random>

std::vector<TileSample> readSplit(const std::filesystem::path& path, bool smoke) {
    std::vector<TileSample> samples = collectReady(path);
    
    if (!smoke) return samples;
    std::shuffle(samples.begin(), samples.end(), std::mt19937(42));
    std::map<std::string, int> counts;
    std::vector<TileSample> subset;
    
    for (const TileSample& sample : samples) {
        const std::string source = sourceName(sample);
        if (counts[source] < 32) {
            subset.push_back(sample);
            counts[source]++;
        }
    }
    return subset;
}

int positiveNumber(const std::string& text) {
    int value = std::stoi(text);
    
    if (value <= 0 || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Invalid number: " + text);
    return value;
}

TrainConfig readTrainConfig(int argc, char* argv[]) {
    TrainConfig config;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--smoke") config.smoke = true;
        else if (arg == "--resume") config.resume = true;
        else if (arg == "--adaptive") config.adaptive = true;
        else if (i + 1 == argc) throw std::invalid_argument("Missing value for " + arg);
        else if (arg == "--output") config.output = argv[++i];
        else if (arg == "--epochs") config.epochs = positiveNumber(argv[++i]);
        else if (arg == "--batch-size") config.batchSize = positiveNumber(argv[++i]);
        else if (arg == "--stop-after") config.stopAfter = positiveNumber(argv[++i]);
        else throw std::invalid_argument("Unknown option: " + arg);
    }

    if (config.stopAfter && !config.smoke)
        throw std::invalid_argument("--stop-after requires --smoke");
    if (!config.epochs)
        config.epochs = config.smoke ? 2 : 40;
    if (config.output.empty())
        config.output = config.smoke ? "outputs/simple_smoke" : "outputs/simple_train";
    return config;
}

int main(int argc, char* argv[]) {
    try {
        TrainConfig config = readTrainConfig(argc, argv);
        const std::filesystem::path root = "data/prepared";
        std::vector<TileSample> train = readSplit(root / "train", config.smoke);
        std::vector<TileSample> val = readSplit(root / "val", config.smoke);
        trainModel(train, val, config);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

