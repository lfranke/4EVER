#include <torch/extension.h>
#include "rasterization_api.h"
#include "appearance.h"
#include "adam.h"
#include "filter3d.h"
#include "densification_api.h"
#include <pybind11_json/pybind11_json.hpp>

namespace rasterization_api = faster_htgs4d::rasterization;
namespace adam_api = faster_htgs4d::adam;
namespace filter3d_api = faster_htgs4d::filter3d;
namespace densification_api = faster_htgs4d::densification;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("set_rtc_dirs", &rasterization_api::set_rtc_dirs);
    py::class_<rasterization_api::Rasterizer>(m, "Rasterizer")
        .def(py::init<>())
        .def("set_appearance", &rasterization_api::Rasterizer::set_appearance)
        .def("set_residual_mlp", &rasterization_api::Rasterizer::set_residual_mlp);
    m.def("forward", &rasterization_api::forward_wrapper);
    m.def("backward", &rasterization_api::backward_wrapper);
    m.def("inference", &rasterization_api::inference_wrapper);
    m.def("adam_step", &adam_api::adam_step_wrapper);
    m.def("adam_step_observation_clock", &adam_api::adam_step_observation_clock_wrapper);
    m.def("update_3d_filter", &filter3d_api::update_3d_filter_wrapper);
    m.def("compute_dead_mask", &densification_api::dead_mask_wrapper);
    m.def("relocation_adjustment", &densification_api::relocation_wrapper);
}
