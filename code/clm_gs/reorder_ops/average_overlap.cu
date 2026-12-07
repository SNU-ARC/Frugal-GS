#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "average_overlap.h"

__global__ void average_overlap_kernel(
    int num_gaussians,
    int num_images,
    int packed_width,
    const float* means,
    const uint8_t* bitmap,
    float* results
) {
    // Paper Sec. 4.1 and Fig. 6: compute the centroid of Gaussians shared by
    // each camera pair for the viewpoint-direction similarity test.
    const int image_id = blockIdx.x;
    const int tid = threadIdx.x;

    if (image_id >= num_images) {
        return;
    }

    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    int cnt = 0;
    const uint8_t* image_bitmap = bitmap + static_cast<size_t>(image_id) * static_cast<size_t>(packed_width);

    __shared__ float shared_x[256];
    __shared__ float shared_y[256];
    __shared__ float shared_z[256];
    __shared__ int shared_count[256];

    for (int byte = tid; byte < packed_width; byte += blockDim.x) {
        const uint8_t bits = image_bitmap[byte];
        if (!bits) {
            continue;
        }

        const int base = byte * 8;
        #pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            const int gaussian_id = base + bit;
            if (gaussian_id >= num_gaussians) {
                break;
            }

            const int enabled = (bits >> bit) & 1;
            const float scale = static_cast<float>(enabled);
            const float* mean = means + gaussian_id * 3;
            sx += mean[0] * scale;
            sy += mean[1] * scale;
            sz += mean[2] * scale;
            cnt += enabled;
        }
    }

    shared_x[tid] = sx;
    shared_y[tid] = sy;
    shared_z[tid] = sz;
    shared_count[tid] = cnt;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared_x[tid] += shared_x[tid + offset];
            shared_y[tid] += shared_y[tid + offset];
            shared_z[tid] += shared_z[tid + offset];
            shared_count[tid] += shared_count[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float* out = results + image_id * 3;
        const int total = shared_count[0];
        if (total > 0) {
            const float inv = 1.0f / static_cast<float>(total);
            out[0] = shared_x[0] * inv;
            out[1] = shared_y[0] * inv;
            out[2] = shared_z[0] * inv;
        } else {
            out[0] = 0.0f;
            out[1] = 0.0f;
            out[2] = 0.0f;
        }
    }
}

void average_overlap_kernel_launcher(
    int num_gaussians,
    int num_images,
    int packed_width,
    const float* means,
    const uint8_t* bitmap,
    float* results
) {
    const dim3 blocks(num_images);
    const dim3 threads(256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    average_overlap_kernel<<<blocks, threads, 0, stream>>>(
        num_gaussians,
        num_images,
        packed_width,
        means,
        bitmap,
        results
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "average_overlap kernel launch failed: ", cudaGetErrorString(err));
}
