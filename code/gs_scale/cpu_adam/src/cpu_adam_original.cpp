#include <torch/all.h>
#include <torch/csrc/autograd/function.h>
#include <torch/serialize/tensor.h>
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>
#include <tuple>
#include "cpu_adam.h"
#include "vec/vec.h"
#include <cmath>
#include <ATen/record_function.h>
#include <omp.h>
#include <cstdlib>
#include <Python.h>

using namespace at::vec;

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

  const int64_t size = total_size;
  const int64_t vec_size = Vec::size();

  omp_set_num_threads(64);
  #pragma omp parallel for
  for (int64_t d = 0; d < size - (size % vec_size); d += vec_size) {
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

  #pragma omp parallel for
  for (int64_t d = size - (size % vec_size); d < size; d++) {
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


std::tuple<at::Tensor, at::Tensor> calculate_update_ids(at::Tensor valid_ids, at::Tensor counter, int total_num) {

    RECORD_FUNCTION("calculate_update_ids", {valid_ids, counter});

    int nvalid = valid_ids.size(0);
    int *valid_ids_ptr = valid_ids.data_ptr<int>();
    int *counter_ptr = counter.data_ptr<int>();
    
    char *bitmap = (char*)malloc(total_num);

    omp_set_num_threads(64);
    #pragma omp parallel for
    for (int idx = 0; idx < total_num; ++idx) {
        int i_i = idx / 8;
        int i_j = idx % 8;
        int shift = 4 * (7 - i_j);
        int val = (counter_ptr[i_i] >> shift) & 0xF;
        if (val == 15)
            bitmap[idx] = 1;
        else
            bitmap[idx] = 0;
    }

    #pragma omp parallel for
    for (int idx = 0; idx < nvalid; ++idx) {
        int val = valid_ids_ptr[idx];
        bitmap[val] = 1;
    }

    int nupdate = 0;
    #pragma omp parallel for reduction(+:nupdate)
    for (int idx = 0; idx < total_num; ++idx) {
        if (bitmap[idx] == 1)
            nupdate += 1;
    }

    int nnonupdate = total_num - nupdate;
    at::Tensor update_ids_tensor = at::empty({nupdate}, valid_ids.options().dtype(torch::kInt));
    at::Tensor nonupdate_ids_tensor = at::empty({nnonupdate}, valid_ids.options().dtype(torch::kInt));
    int *update_ids = update_ids_tensor.data_ptr<int>();
    int *nonupdate_ids = nonupdate_ids_tensor.data_ptr<int>();

    int num_threads = omp_get_max_threads();
    std::vector<std::vector<int>> update_locals(num_threads);
    std::vector<std::vector<int>> nonupdate_locals(num_threads);

    // Local collection
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& vbuf = update_locals[tid];
        auto& nbuf = nonupdate_locals[tid];

        #pragma omp for
        for (int64_t i = 0; i < total_num; ++i) {
            if (bitmap[i] == 1)
                vbuf.push_back(i);
            else
                nbuf.push_back(i);
        }
    }

    std::vector<int64_t> v_offsets(num_threads + 1, 0);
    std::vector<int64_t> n_offsets(num_threads + 1, 0);
    for (int t = 0; t < num_threads; ++t) {
        v_offsets[t + 1] = v_offsets[t] + update_locals[t].size();
        n_offsets[t + 1] = n_offsets[t] + nonupdate_locals[t].size();
    }

    #pragma omp parallel for
    for (int t = 0; t < num_threads; ++t) {
        std::copy(update_locals[t].begin(), update_locals[t].end(), update_ids + v_offsets[t]);
        std::copy(nonupdate_locals[t].begin(), nonupdate_locals[t].end(), nonupdate_ids + n_offsets[t]);
    }

    free(bitmap);
    return std::make_tuple(update_ids_tensor, nonupdate_ids_tensor);
}


void update_counter(at::Tensor counter, at::Tensor update_ids, at::Tensor nonupdate_ids) {

    RECORD_FUNCTION("update_counter", {counter, update_ids, nonupdate_ids});

    int nupdate = update_ids.size(0);
    int nnonupdate = nonupdate_ids.size(0);
    int *update_ids_ptr = update_ids.data_ptr<int>();
    int *nonupdate_ids_ptr = nonupdate_ids.data_ptr<int>();
    int *counter_ptr = counter.data_ptr<int>();

    omp_set_num_threads(64);
    #pragma omp parallel for
    for (int idx = 0; idx < nupdate; ++idx) {
        int i = update_ids_ptr[idx];
        int i_i = i / 8;
        int i_j = i % 8;
        int shift = 4 * (7 - i_j);
        int mask = 0xF << shift;
        #pragma omp atomic
        counter_ptr[i_i] &= ~mask;
    }
    #pragma omp parallel for
    for (int idx = 0; idx < nnonupdate; ++idx) {
        int i = nonupdate_ids_ptr[idx];
        int i_i = i / 8;
        int i_j = i % 8;
        int shift = 4 * (7 - i_j);
        int mask = 0xF << shift;
        int val = (((((counter_ptr[i_i] & mask) >> shift) + 1) & 0xF) << shift);
        #pragma omp atomic
        counter_ptr[i_i] &= ~mask;
        #pragma omp atomic
        counter_ptr[i_i] |= val;
    }
}


void adam_deferred_update(at::Tensor weight, at::Tensor grad, at::Tensor exp_avg, at::Tensor exp_avg_sq, at::Tensor valid_ids, at::Tensor counter,
    int step, float lr, float beta1, float beta2, float eps) {

    RECORD_FUNCTION("adam_deferred_update", {weight, grad, exp_avg, exp_avg_sq, valid_ids, counter});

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

    int *valid_ids_ptr = valid_ids.data_ptr<int>();
    float *w_ptr_base = weight.data_ptr<float>();
    float *g_ptr_base = grad.data_ptr<float>();
    float *m_ptr_base = exp_avg.data_ptr<float>();
    float *v_ptr_base = exp_avg_sq.data_ptr<float>();
    int *counter_ptr = counter.data_ptr<int>();

    omp_set_num_threads(64);

    // Precomputed corrections and power values.
    float scale = beta1 / std::sqrt(beta2);
    float correction[16];
    float beta1_pow[16];
    float beta2_pow[16];
    beta1_pow[0] = beta1;
    beta1_pow[1] = beta1 * beta1;
    beta2_pow[0] = beta2;
    beta2_pow[1] = beta2 * beta2;
    correction[0] = 0;
    correction[1] = (lr * beta1) / ((std::sqrt(beta2 / (1 - std::pow(beta2, step - 1))) + eps) * (1 - std::pow(beta1, step - 1)));
    for (int i = 2; i < 16; i++) {
        correction[i] = scale * correction[i-1] + (lr * beta1) / ((std::sqrt(beta2 / (1 - std::pow(beta2, step - i))) + eps) * (1 - std::pow(beta1, step - i)));
        beta1_pow[i] = beta1 * beta1_pow[i-1];
        beta2_pow[i] = beta2 * beta2_pow[i-1];
    }

    #pragma omp parallel for
    for (int idx = 0; idx < nvalid; ++idx) {
        int i = valid_ids_ptr[idx];
        int i_i = i / 8;
        int i_j = i % 8;
        int shift = (7 - i_j) * 4;
        int counter_val = ((counter_ptr[i_i] >> shift) & 0xF);

        float* w_ptr = w_ptr_base + i * row_size;
        float* g_ptr = g_ptr_base + i * row_size;
        float* m_ptr = m_ptr_base + i * row_size;
        float* v_ptr = v_ptr_base + i * row_size;

        float correction_val = correction[counter_val];
        float beta1_pow_val = beta1_pow[counter_val];
        float beta2_pow_val = beta2_pow[counter_val];

        for (int d = 0; d < row_size; ++d) {
            // Restore weight and optimizer states
            float w = w_ptr[d];
            float g = g_ptr[d];
            float m_prev = m_ptr[d];
            float v_prev = v_ptr[d];
            float m = beta1_pow_val * m_prev + (1 - beta1) * g;
            float v = beta2_pow_val * v_prev + (1 - beta2) * g * g;
            m_ptr[d] = m;
            v_ptr[d] = v;
            w -= correction_val * (m_prev / (std::sqrt(v_prev) + eps));

            // Update weight and optimizer states
            float denom = std::sqrt(v) / bias_correction2_sqrt + eps;
            w_ptr[d] = w - step_size * m / denom;
        }
    }
}


void adam_for_next_with_counter(at::Tensor weight, at::Tensor grad, at::Tensor exp_avg, at::Tensor exp_avg_sq, at::Tensor valid_ids, at::Tensor weight_new, at::Tensor counter,
    int step, float lr, float beta1, float beta2, float eps) {

    RECORD_FUNCTION("adam_for_next_with_counter", {weight, grad, exp_avg, exp_avg_sq, valid_ids, weight_new});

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
    float *g_ptr_base = grad.data_ptr<float>();
    float *m_ptr_base = exp_avg.data_ptr<float>();
    float *v_ptr_base = exp_avg_sq.data_ptr<float>();
    float *w_new_ptr_base = weight_new.data_ptr<float>();
    int *counter_ptr = counter.data_ptr<int>();

    // Precomputed corrections and power values.
    float scale = beta1 / std::sqrt(beta2);
    float correction[16];
    float beta1_pow[16];
    float beta2_pow[16];
    beta1_pow[0] = beta1;
    beta1_pow[1] = beta1 * beta1;
    beta2_pow[0] = beta2;
    beta2_pow[1] = beta2 * beta2;
    correction[0] = 0;
    correction[1] = (lr * beta1) / ((std::sqrt(beta2 / (1 - std::pow(beta2, step - 1))) + eps) * (1 - std::pow(beta1, step - 1)));
    for (int i = 2; i < 16; i++) {
        correction[i] = scale * correction[i-1] + (lr * beta1) / ((std::sqrt(beta2 / (1 - std::pow(beta2, step - i))) + eps) * (1 - std::pow(beta1, step - i)));
        beta1_pow[i] = beta1 * beta1_pow[i-1];
        beta2_pow[i] = beta2 * beta2_pow[i-1];
    }

    omp_set_num_threads(64);
    #pragma omp parallel for
    for (int idx = 0; idx < nvalid; ++idx) {
        int i = valid_ids_ptr[idx];
        int i_i = i / 8;
        int i_j = i % 8;
        int shift = (7 - i_j) * 4;
        int counter_val = ((counter_ptr[i_i] >> shift) & 0xF);

        float* w_ptr = w_ptr_base + i * row_size;
        float* w_new_ptr = w_new_ptr_base + idx * row_size;
        float* g_ptr = g_ptr_base + i * row_size;
        float* m_ptr = m_ptr_base + i * row_size;
        float* v_ptr = v_ptr_base + i * row_size;
        float correction_val = correction[counter_val];
        float beta1_pow_val = beta1_pow[counter_val];
        float beta2_pow_val = beta2_pow[counter_val];

        for (int d = 0; d < row_size; ++d) {
            // Restore weight and optimizer states
            float w = w_ptr[d];
            float g = g_ptr[d];
            float m_prev = m_ptr[d];
            float v_prev = v_ptr[d];
            float m = beta1_pow_val * m_prev + (1 - beta1) * g;
            float v = beta2_pow_val * v_prev + (1 - beta2) * g * g;
            w -= correction_val * (m_prev / (std::sqrt(v_prev) + eps));

            // Update weight and optimizer states
            float denom = std::sqrt(v) / bias_correction2_sqrt + eps;
            w_new_ptr[d] = w - step_size * m / denom;
        }
    }
}


void sparse_adam(at::Tensor weight, at::Tensor grad, at::Tensor exp_avg, at::Tensor exp_avg_sq, at::Tensor valid_ids,
    int step, float lr, float beta1, float beta2, float eps) {

    RECORD_FUNCTION("sparse_adam", {weight, grad, exp_avg, exp_avg_sq, valid_ids});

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
    float *g_ptr_base = grad.data_ptr<float>();
    float *m_ptr_base = exp_avg.data_ptr<float>();
    float *v_ptr_base = exp_avg_sq.data_ptr<float>();

    omp_set_num_threads(64);
    #pragma omp parallel for
    for (int64_t idx = 0; idx < nvalid; ++idx) {
        int64_t i = valid_ids_ptr[idx];

        float* w_ptr = w_ptr_base + i * row_size;
        float* g_ptr = g_ptr_base + i * row_size;
        float* m_ptr = m_ptr_base + i * row_size;
        float* v_ptr = v_ptr_base + i * row_size;

        for (int64_t d = 0; d < row_size; ++d) {
            float g = g_ptr[d];
            float m = beta1 * m_ptr[d] + (1 - beta1) * g;
            float v = beta2 * v_ptr[d] + (1 - beta2) * g * g;
            m_ptr[d] = m;
            v_ptr[d] = v;

            float denom = std::sqrt(v) / bias_correction2_sqrt + eps;
            w_ptr[d] = w_ptr[d] - step_size * m / denom;
        }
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

