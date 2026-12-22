#include "UNet.h"

DoubleConvImpl::DoubleConvImpl(int64_t inChannels, int64_t outChannels, bool useBatchNorm) {
    conv = register_module("conv", torch::nn::Conv2d(torch::nn::Conv2dOptions(inChannels, outChannels, 3).padding(1)));
    conv2 = register_module("conv2", torch::nn::Conv2d(torch::nn::Conv2dOptions(outChannels, outChannels, 3).padding(1)));
    if (useBatchNorm) {
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(outChannels));
        bn2 = register_module("bn2", torch::nn::BatchNorm2d(outChannels));
    }
}

torch::Tensor DoubleConvImpl::forward(torch::Tensor x) {
    x = conv->forward(x);

    if (bn1) {
        x = bn1->forward(x);
    }

    x = torch::relu(x);
    x = conv2->forward(x);

    if (bn2) {
        x = bn2->forward(x);
    }

    return torch::relu(x);
}

BDSUnetImpl::BDSUnetImpl(bool useBatchNorm) {
    enc1 = register_module("enc1", DoubleConv(3, 32, useBatchNorm));
    enc2 = register_module("enc2", DoubleConv(32, 64, useBatchNorm));
    enc3 = register_module("enc3", DoubleConv(64, 128, useBatchNorm));

    bottleneck = register_module("bottleneck", DoubleConv(128, 256, useBatchNorm));

    pool = register_module("pool", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2)));

    up3 = register_module("up3", torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(256, 128, 2).stride(2)));
    up2 = register_module("up2", torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(128, 64, 2).stride(2)));
    up1 = register_module("up1", torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(64, 32, 2).stride(2)));

    dec3 = register_module("dec3", DoubleConv(256, 128, useBatchNorm));
    dec2 = register_module("dec2", DoubleConv(128, 64, useBatchNorm));
    dec1 = register_module("dec1", DoubleConv(64, 32, useBatchNorm));

    final_conv = register_module("final_conv", torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 1, 1)));
}

torch::Tensor BDSUnetImpl::forward(torch::Tensor x) {
    torch::Tensor e1 = enc1->forward(x);
    torch::Tensor e2 = enc2->forward(pool->forward(e1));
    torch::Tensor e3 = enc3->forward(pool->forward(e2));
    torch::Tensor bottom = bottleneck->forward(pool->forward(e3));
    torch::Tensor d3 = up3->forward(bottom);

    d3 = torch::cat({d3, e3}, 1);
    d3 = dec3->forward(d3);

    torch::Tensor d2 = up2->forward(d3);

    d2 = torch::cat({d2, e2}, 1);
    d2 = dec2->forward(d2);

    torch::Tensor d1 = up1->forward(d2);

    d1 = torch::cat({d1, e1}, 1);
    d1 = dec1->forward(d1);

    return final_conv->forward(d1);
}