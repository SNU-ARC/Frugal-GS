#include <torch/all.h>
#include <torch/csrc/autograd/function.h>
#include <torch/serialize/tensor.h>
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>
#include "cpu_adam.h"
#include "vec/vec.h"
#include <cmath>
#include <ATen/record_function.h>
#include <omp.h>
#include <thread>
#include <iostream>

using namespace at::vec;

void update_kernel(int i, int64_t total_size, int64_t nthreads, float* param_data, float* exp_avg_data, float* exp_avg_sq_data, float* grad_data,
    float step_size, float bias_correction2_sqrt, float exp_avg_grad_coefficient, float exp_avg_sq_grad_coefficient, 
    float beta2, float learning_rate, float weight_decay, float eps) {
    
    using Vec = at::vec::Vectorized<float>;

    int64_t size = (total_size / nthreads);
    int64_t begin = size * i;
    int64_t end = begin + size;
    if (i == nthreads-1)
        end = total_size;

    // local pointers
    float* param_ptr = param_data + begin;
    float* exp_avg_ptr = exp_avg_data + begin;
    float* exp_avg_sq_ptr = exp_avg_sq_data + begin;
    float* grad_ptr = grad_data + begin;

    int64_t d = 0;
    for (; d < size - (size % Vec::size()); d += Vec::size()) {
      Vec param_vec = Vec::loadu(param_ptr + d);
      Vec grad_vec = Vec::loadu(grad_ptr + d);
      if (weight_decay != 0.f) {
        // only accumulate weight decay when weight_decay != 0 to avoid NaN
        // propagation from param to grad
        grad_vec += param_vec * Vec(weight_decay);
      }

      Vec exp_avg_vec = Vec::loadu(exp_avg_ptr + d);
      // exp_avg.lerp_(grad, 1 - beta1)
      // exactly match
      // https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/LerpKernel.cpp
      const Vec lerp_weight = Vec(exp_avg_grad_coefficient);
      auto mask = lerp_weight.abs() < Vec(0.5);
      auto coeff = Vec::blendv(lerp_weight - Vec(1), lerp_weight, mask);
      auto base = Vec::blendv(grad_vec, exp_avg_vec, mask);
      exp_avg_vec = fmadd(coeff, grad_vec - exp_avg_vec, base);

      Vec exp_avg_sq_vec = Vec::loadu(exp_avg_sq_ptr + d) * Vec(beta2) +
          Vec(exp_avg_sq_grad_coefficient) * grad_vec * grad_vec;
      exp_avg_vec.store(exp_avg_ptr + d);
      exp_avg_sq_vec.store(exp_avg_sq_ptr + d);

      Vec denom_vec;
      denom_vec = exp_avg_sq_vec.sqrt() / Vec(bias_correction2_sqrt) + Vec(eps);
      param_vec = param_vec - Vec(step_size) * exp_avg_vec / denom_vec;
      param_vec.store(param_ptr + d);
    }
    for (; d < size; d++) {
      float grad_val = grad_ptr[d];
      if (weight_decay != 0.f) {
        // only accumulate weight decay when weight_decay != 0 to avoid NaN
        // propagation from param to grad
        grad_val += param_ptr[d] * weight_decay;
      }
      // exp_avg.lerp_(grad, 1 - beta1)
      // exactly match
      // https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/LerpKernel.cpp
      auto is_lerp_weight_small = std::abs(exp_avg_grad_coefficient) < 0.5;
      if (is_lerp_weight_small) {
        exp_avg_ptr[d] = exp_avg_ptr[d] +
            exp_avg_grad_coefficient * (grad_val - exp_avg_ptr[d]);
      } else {
        exp_avg_ptr[d] = grad_val -
            (grad_val - exp_avg_ptr[d]) * (1 - exp_avg_grad_coefficient);
      }
      exp_avg_sq_ptr[d] = exp_avg_sq_ptr[d] * beta2 +
          exp_avg_sq_grad_coefficient * grad_val * grad_val;
      float demon_val;
      demon_val = std::sqrt(exp_avg_sq_ptr[d]) / bias_correction2_sqrt + eps;
      param_ptr[d] = param_ptr[d] - step_size * exp_avg_ptr[d] / demon_val;
    }
}

void adam_fused_step_kernel(
    at::Tensor param,
    at::Tensor exp_avg,
    at::Tensor exp_avg_sq,
    at::Tensor grad,
    float step,
    float beta1,
    float beta2,
    float learning_rate,
    float weight_decay,
    float eps) {

  RECORD_FUNCTION("adam_fused_step_kernel", {param, exp_avg, exp_avg_sq, grad});
  float bias_correction1 = 1 - std::pow(beta1, step);
  float step_size = learning_rate / bias_correction1;
  float bias_correction2 = 1 - std::pow(beta2, step);
  float bias_correction2_sqrt = std::sqrt(bias_correction2);
  float exp_avg_grad_coefficient = 1 - beta1;
  float exp_avg_sq_grad_coefficient = 1 - beta2;

  float* param_data = param.data_ptr<float>();
  float* exp_avg_data = exp_avg.data_ptr<float>();
  float* exp_avg_sq_data = exp_avg_sq.data_ptr<float>();
  float* grad_data = grad.data_ptr<float>();

  using Vec = at::vec::Vectorized<float>;
  int64_t total_size = param.numel();

  // update momentum vt and mt
  // also accumulate sum of param_norm and rtw_norm
  float* param_ptr = param_data;
  float* exp_avg_ptr = exp_avg_data;
  float* exp_avg_sq_ptr = exp_avg_sq_data;
  float* grad_ptr = grad_data;

  int64_t nthreads = 64;
  
  std::vector<std::thread> threads;
  for (int i = 0; i < nthreads; i++) {
      threads.push_back(std::thread(update_kernel, i, total_size, nthreads, param_data, exp_avg_data, exp_avg_sq_data, grad_data, 
        step_size, bias_correction2_sqrt, exp_avg_grad_coefficient, exp_avg_sq_grad_coefficient, beta2, learning_rate, weight_decay, eps));
  }

  for(auto& thread: threads) {
      thread.join();
  }
}


void adam_for_next(at::Tensor weight, at::Tensor grad, at::Tensor exp_avg, at::Tensor exp_avg_sq, at::Tensor valid_ids, at::Tensor weight_new,
    int step, float lr, float beta1, float beta2, float eps) {

    RECORD_FUNCTION("adam_for_next", {weight, grad, exp_avg, exp_avg_sq, valid_ids, weight_new});

    int nvalid = valid_ids.size(0);
    int row_size = 1;
    for (int i = 1; i < weight.dim(); ++i) {
        row_size *= weight.size(i);
    }

    step += 1;
    const float bias_correction1 = 1 - std::pow(beta1, step);
    const float bias_correction2 = 1 - std::pow(beta2, step);
    const float step_size = lr / bias_correction1;
    const float bias_correction2_sqrt = std::sqrt(bias_correction2);

    long int *valid_ids_ptr = valid_ids.data_ptr<int64_t>();
    float *w_ptr_base = weight.data_ptr<float>();
    float *w_new_ptr_base = weight_new.data_ptr<float>();
    float *g_ptr_base = grad.data_ptr<float>();
    float *m_ptr_base = exp_avg.data_ptr<float>();
    float *v_ptr_base = exp_avg_sq.data_ptr<float>();

    omp_set_num_threads(64);
    #pragma omp parallel for
    for (int64_t idx = 0; idx < nvalid; ++idx) {
        int64_t i = valid_ids_ptr[idx];

        float* w_ptr = w_ptr_base + i * row_size;
        float* w_new_ptr = w_new_ptr_base + idx * row_size;
        float* g_ptr = g_ptr_base + i * row_size;
        float* m_ptr = m_ptr_base + i * row_size;
        float* v_ptr = v_ptr_base + i * row_size;

        for (int64_t d = 0; d < row_size; ++d) {
            float g = g_ptr[d];
            float m = beta1 * m_ptr[d] + (1 - beta1) * g;
            float v = beta2 * v_ptr[d] + (1 - beta2) * g * g;

            float denom = std::sqrt(v) / bias_correction2_sqrt + eps;
            w_new_ptr[d] = w_ptr[d] - step_size * m / denom;
        }
    }
}


void index_copy(at::Tensor src, at::Tensor indices, at::Tensor dest) {

    RECORD_FUNCTION("index_copy", {src, indices, dest});
    int nvalid = indices.size(0);
    int row_size = 1;
    for (int i = 1; i < src.dim(); ++i) {
        row_size *= src.size(i);
    }

    TORCH_CHECK(dest.size(0) == nvalid, "size(0) of indices and dest must be the same")
    TORCH_CHECK(src.is_contiguous(), "src is not contiguous")
    TORCH_CHECK(dest.is_contiguous(), "dest is not contiguous")
    TORCH_CHECK(indices.is_contiguous(), "indices is not contiguous")

    float *src_base_ptr = src.data_ptr<float>();
    float *dest_base_ptr = dest.data_ptr<float>();
    long int *indices_ptr = indices.data_ptr<int64_t>();

    #pragma omp parallel for
    for (int64_t idx = 0; idx < nvalid; ++idx) {
        int64_t i = indices_ptr[idx];
        float* src_ptr = src_base_ptr + i * row_size;
        float* dest_ptr = dest_base_ptr + idx * row_size;

        for (int64_t d = 0; d < row_size; ++d) {
            dest_ptr[d] = src_ptr[d];
        }
    }
}

