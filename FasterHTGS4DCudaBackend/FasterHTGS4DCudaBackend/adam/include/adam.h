#pragma once

#include <torch/extension.h>
#include <variant>
#include <vector>

namespace faster_htgs4d::adam {

    void adam_step_wrapper(
        const torch::Tensor& param_grad,
        torch::Tensor& param,
        torch::Tensor& exp_avg,
        torch::Tensor& exp_avg_sq,
        const int step_count,
        const std::variant<double, std::vector<double>>& learning_rate,
        const double beta1,
        const double beta2,
        const double epsilon);

    void adam_step_observation_clock_wrapper(
        const torch::Tensor& param_grad,
        torch::Tensor& param,
        torch::Tensor& exp_avg,
        torch::Tensor& exp_avg_sq,
        const torch::Tensor& visible,
        const torch::Tensor& steps,
        const torch::Tensor& visibility,
        const std::variant<double, std::vector<double>>& learning_rate,
        const double beta1,
        const double beta2,
        const double epsilon,
        const double gamma,
        const double min_visibility);

}
