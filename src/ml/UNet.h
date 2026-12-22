#pragma once
#include <torch/torch.h>

struct DoubleConvImpl : torch::nn::Module {

    torch::nn::Conv2d conv{nullptr}, conv2{nullptr};

    torch::nn::BatchNorm2d bn1{nullptr}, bn2{nullptr};

    DoubleConvImpl(int64_t inChannels, int64_t outChannels, bool useBatchNorm = false);
    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(DoubleConv);

struct BDSUnetImpl : torch::nn::Module {
    DoubleConv enc1{nullptr}, enc2{nullptr}, enc3{nullptr};
    DoubleConv bottleneck{nullptr};

    DoubleConv dec3{nullptr}, dec2{nullptr}, dec1{nullptr};

    torch::nn::Conv2d final_conv{nullptr};
    torch::nn::MaxPool2d pool{nullptr};
    torch::nn::ConvTranspose2d up1{nullptr}, up2{nullptr}, up3{nullptr};

    BDSUnetImpl(bool useBatchNorm = false);
    torch::Tensor forward(torch::Tensor x);
};

TORCH_MODULE(BDSUnet);
