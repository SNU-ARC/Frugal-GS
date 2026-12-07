#include <cstdint>

#include <torch/extension.h>

#include "average_overlap.h"

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)

torch::Tensor average_overlap(torch::Tensor means_tensor, torch::Tensor bitmap_tensor) {
    CHECK_INPUT(means_tensor);
    CHECK_INPUT(bitmap_tensor);

    TORCH_CHECK(means_tensor.dim() == 2, "`means_tensor` must have shape [N, 3].");
    TORCH_CHECK(means_tensor.size(1) == 3, "`means_tensor` must have shape [N, 3].");
    TORCH_CHECK(
        means_tensor.scalar_type() == torch::kFloat32,
        "`means_tensor` must have dtype float32."
    );
    TORCH_CHECK(bitmap_tensor.dim() == 2, "`bitmap_tensor` must have shape [M, L].");
    TORCH_CHECK(
        bitmap_tensor.scalar_type() == torch::kUInt8,
        "`bitmap_tensor` must have dtype uint8."
    );

    const int num_gaussians = static_cast<int>(means_tensor.size(0));
    const int num_images = static_cast<int>(bitmap_tensor.size(0));
    const int packed_width = static_cast<int>(bitmap_tensor.size(1));

    auto results_tensor = torch::empty(
        {num_images, 3},
        torch::TensorOptions().device(means_tensor.device()).dtype(torch::kFloat32)
    );

    average_overlap_kernel_launcher(
        num_gaussians,
        num_images,
        packed_width,
        means_tensor.data_ptr<float>(),
        bitmap_tensor.data_ptr<uint8_t>(),
        results_tensor.data_ptr<float>()
    );

    return results_tensor;
}
