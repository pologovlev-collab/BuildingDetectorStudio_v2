#include "Trainer.h"
#include "Augmentation.h"
#include "Metrics.h"
#include "UNet.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <sstream>

namespace fs = std::filesystem;

namespace {
    torch::Device trainingDevice() {
        return torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
    }

    TrainingBatch loadBatch(const std::vector<TileSample> &samples, size_t start, size_t end, bool training, size_t seed = 0) {
        std::mt19937 rng(static_cast<unsigned>(seed));
        if (training)
            torch::manual_seed(seed);

        std::vector<torch::Tensor> images, masks;
        AugmentationConfig options;
        constexpr int size = bds::kTileSize;

        for (size_t i = start; i < end; ++i) {
            torch::Tensor image = loadImage(samples[i].imagePath);
            torch::Tensor mask = loadMask(samples[i].maskPath);

            TORCH_CHECK(
                image.sizes() == torch::IntArrayRef({3, size, size}) &&
                mask.sizes() == torch::IntArrayRef({1, size, size}),
                samples[i].imagePath);

            if (training)
                augmentSample(image, mask, options, rng);

            images.push_back(image);
            masks.push_back(mask);
        }

        torch::Device device = trainingDevice();
        return {torch::stack(images).to(device), torch::stack(masks).to(device)};
    }

    double trainBatch(BDSUnet &model, torch::optim::Adam &adam, const TrainingBatch &batch) {
        adam.zero_grad();

        torch::Tensor logits = model->forward(batch.images);
        torch::Tensor loss = segmentationLoss(logits, batch.masks);
        double value = loss.item<double>();
        TORCH_CHECK(std::isfinite(value), "Invalid training loss");

        loss.backward();
        adam.step();

        return value;
    }

    ValidationResult validate(BDSUnet &model, const std::vector<TileSample> &val, size_t batchSize) {
        model->eval();
        torch::NoGradGuard guard;

        SegmentationMetrics total;
        double sum = 0;

        for (size_t i = 0; i < val.size(); i += batchSize) {
            size_t end = std::min(i + batchSize, val.size());
            TrainingBatch batch = loadBatch(val, i, end, false);
            torch::Tensor logits = model->forward(batch.images);
            sum += segmentationLoss(logits, batch.masks).item<double>() * (end - i);
            total.add(calculateMetrics(batch.masks, logits));
        }

        return {sum / val.size(), total.dice(), total.iou()};
    }

    void saveCheckpoint(const fs::path &path, BDSUnet &model, torch::optim::Adam &adam, const TrainingProgress &p, const std::string &id) {
        torch::serialize::OutputArchive file;
        torch::serialize::OutputArchive weights(file.compilation_unit()), optimizer(file.compilation_unit());

        model->save(weights);
        adam.save(optimizer);
        file.write("model", weights);
        file.write("adam", optimizer);

        std::ostringstream data;
        data << std::setprecision(17) << id << ' ' << p.epoch << ' ' << p.next << ' ' << p.lossSum << ' ' << p.bestDice
             << ' ' << p.lr << ' ' << p.reference << ' ' << p.stale << ' ' << p.cooldown << '\n'
             << p.history;
        file.write("progress", c10::IValue(data.str()));

        file.save_to(path.string() + ".tmp");
        fs::rename(path.string() + ".tmp", path);
    }

    TrainingProgress restore(const fs::path &path, BDSUnet &model, torch::optim::Adam &adam, const std::string &id) {
        torch::serialize::InputArchive file, weights, optimizer;
        file.load_from(path.string(), trainingDevice());

        c10::IValue data;
        file.read("progress", data);

        TrainingProgress p;
        std::string savedId;
        std::istringstream input(data.toStringRef());
        input >> savedId >> p.epoch >> p.next >> p.lossSum >> p.bestDice >> p.lr >> p.reference >> p.stale >> p.cooldown;
        TORCH_CHECK(input && savedId == id, "Incompatible checkpoint or training options");

        std::getline(input >> std::ws, p.history, '\0');
        file.read("model", weights);
        model->load(weights);
        file.read("adam", optimizer);

        adam.load(optimizer);
        return p;
    }

    struct TrainingRun {
        const TrainConfig &config;
        std::string id;
        TrainingProgress progress;
        int steps = 0;
    };

    std::string trainingId(size_t trainSize, size_t valSize, const TrainConfig &config) {
        std::ostringstream id;
        id << trainSize << '-' << valSize << '-' << config.batchSize << '-'
           << config.smoke << '-' << config.adaptive << '-'
           << fs::last_write_time("data/prepared/manifest.csv").time_since_epoch().count();
        return id.str();
    }

    bool trainEpoch(BDSUnet &model, torch::optim::Adam &adam, std::vector<TileSample> samples, TrainingRun &run) {
        TrainingProgress &p = run.progress;
        model->train();
        for (torch::optim::OptimizerParamGroup &group : adam.param_groups())
            group.options().set_lr(p.lr);

        std::shuffle(samples.begin(), samples.end(), std::mt19937(42 + p.epoch));
        std::cout << "Epoch " << p.epoch + 1 << " | start " << p.next << " | lr " << p.lr << std::endl;

        while (p.next < samples.size()) {
            size_t end = std::min(p.next + run.config.batchSize, samples.size());
            size_t seed = 42 + p.epoch * samples.size() + p.next;
            TrainingBatch batch = loadBatch(samples, p.next, end, true, seed);
            p.lossSum += trainBatch(model, adam, batch) * (end - p.next);
            p.next = end;
            ++run.steps;

            bool stop = run.steps == run.config.stopAfter;
            if (run.steps % 500 == 0 || stop) {
                saveCheckpoint(run.config.output / "checkpoint.pt", model, adam, p, run.id);
                std::cout << "Saved at " << p.next << '/' << samples.size() << std::endl;
            }
            if (stop)
                return false;
        }
        return true;
    }

    void finishEpoch(BDSUnet &model, torch::optim::Adam &adam, TrainingRun &run, const ValidationResult &result) {
        TrainingProgress &p = run.progress;
        const fs::path &dir = run.config.output;
        TORCH_CHECK(std::isfinite(result.loss) && std::isfinite(result.dice), "Invalid validation");

        ++p.epoch;
        std::ostringstream row;
        row << std::setprecision(12) << p.epoch << ',' << p.lossSum / p.next << ',' << result.loss << ','
            << result.dice << ',' << result.iou << ',' << p.lr << '\n';
        p.history += row.str();
        p.next = 0;
        p.lossSum = 0;

        torch::save(model, (dir / "unet_last.pt").string());
        if (result.dice > p.bestDice) {
            p.bestDice = result.dice;
            torch::save(model, (dir / "unet_best.pt").string());
        }

        if (run.config.adaptive)
            p.updateRate(result.dice);

        saveCheckpoint(dir / "checkpoint.pt", model, adam, p, run.id);
        std::ofstream csv(dir / "metrics.csv");
        TORCH_CHECK(csv << p.history << std::flush, "Cannot write metrics");

        std::cout << "Dice " << result.dice << " | IoU " << result.iou << std::endl;
    }
}

void trainModel(const std::vector<TileSample> &train, const std::vector<TileSample> &val, const TrainConfig &config) {
    const fs::path &dir = config.output;
    TORCH_CHECK(config.resume || !fs::exists(dir) || fs::is_empty(dir), "Use --resume or a new output");
    fs::create_directories(dir);

    torch::manual_seed(42);
    BDSUnet model(true);
    model->to(trainingDevice());

    TrainingRun run{config, trainingId(train.size(), val.size(), config), {}};
    TrainingProgress &p = run.progress;
    if (config.adaptive)
        p.lr = 0.0005;
    torch::optim::Adam adam(model->parameters(), torch::optim::AdamOptions(p.lr));

    if (config.resume)
        p = restore(dir / "checkpoint.pt", model, adam, run.id);
    TORCH_CHECK(p.next <= train.size() && p.epoch <= config.epochs, "Invalid progress");

    while (p.epoch < config.epochs) {
        if (!trainEpoch(model, adam, train, run))
            return;

        ValidationResult result = validate(model, val, config.batchSize);
        finishEpoch(model, adam, run, result);
    }
}
