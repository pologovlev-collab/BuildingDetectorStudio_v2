#pragma once
#include "BuildingDataset.h"
#include <algorithm>

struct TrainConfig {
    int epochs = 0;
    int batchSize = 8;
    int stopAfter = 0;
    bool smoke = false;
    bool resume = false;
    bool adaptive = false;
    std::filesystem::path output;
};

struct TrainingProgress {
    int epoch = 0;
    size_t next = 0;
    double lossSum = 0, bestDice = -1;
    double lr = 0.001;
    double reference = -1;
    int stale = 0, cooldown = 0;
    std::string history = "epoch,train_loss,val_loss,dice,iou,lr\n";

    void updateRate(double dice) {
        const bool improved = dice > reference + 0.002;
        if (improved) reference = dice;
        if (improved || cooldown) {
            stale = 0;
            cooldown = 0;
        } else if (++stale == 3) {
            lr = std::max(0.001 / 32, lr / 2);
            stale = 0;
            cooldown = 1;
        }
    }
};

struct TrainingBatch { torch::Tensor images, masks; };
struct ValidationResult { double loss, dice, iou; };

void trainModel(const std::vector<TileSample>& train,const std::vector<TileSample>& val, const TrainConfig& config);
