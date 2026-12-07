#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "average_overlap.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("average_overlap", &average_overlap, "average_overlap");
}
