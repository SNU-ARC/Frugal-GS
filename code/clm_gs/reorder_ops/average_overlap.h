#pragma once

#include <cstdint>

#include <torch/extension.h>

void average_overlap_kernel_launcher(
    int num_gaussians,
    int num_images,
    int packed_width,
    const float* means,
    const uint8_t* bitmap,
    float* results
);

torch::Tensor average_overlap(torch::Tensor means_tensor, torch::Tensor bitmap_tensor);
