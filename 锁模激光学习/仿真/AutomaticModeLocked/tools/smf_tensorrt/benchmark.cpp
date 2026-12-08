#include "construction/InitOpticalField.hpp"
#include "json/ReJson.hpp"
#include "optical_element/SMF.hpp"
#include "optical_element/SMFOpenVINO.hpp"
#include "optical_element/SMFTensorRT.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>

//纯仿真比较，计时包含输入打包、GPU传输、完整传播和输出重组。
int main(int argc, char **argv)
{
    const std::filesystem::path project_directory = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    const std::filesystem::path config_path = argc > 1 ? argv[1] : project_directory / "config/config.json";
    const int iterations = argc > 2 ? std::stoi(argv[2]) : 10;
    const bool compare_openvino = argc > 3 && std::string(argv[3]) == "--openvino";
    const bool inference_only = argc > 3 && std::string(argv[3]) == "--tensorrt-only";
    if (iterations < 1)
    {
        throw std::invalid_argument("迭代数必须大于0");
    }
    ReJson config(config_path.string());
    const cv::FileNode basic = config.config_["basic_config"];
    const cv::FileNode settings = basic["SMF"];
    SMFTensorRT::prepare_models(config_path.string());
    if (compare_openvino)
    {
        SMFOpenVINO::prepare_models(config_path.string());
    }
    const OpticalField field = init_gauss_optical_field(basic);
    const OpticalInputs inputs{{"in",std::cref(field)}};
    const auto measure = [&](OpticalElement &element, OpticalOutputs &outputs)
    {
        element.propagate(inputs);
        const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        for (int index = 0; index < iterations; ++index)
        {
            outputs = element.propagate(inputs);
        }
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - started).count() / iterations;
    };
    for (const cv::FileNode &element : config.config_["elements"])
    {
        if (static_cast<std::string>(element["type"]) != "SMF")
        {
            continue;
        }
        const cv::FileNode parameters = element["parameters"];
        const double gamma = static_cast<double>(parameters["gamma_per_w_m"]);
        const double length = static_cast<double>(parameters["length_m"]);
        const double beta2 = static_cast<double>(parameters["beta2_ps2_per_km"]);
        const double step = static_cast<double>(settings["step_length_m"]);
        const std::string name = static_cast<std::string>(element["name"]);
        const std::filesystem::path model_directory = config_path.parent_path() / static_cast<std::string>(settings["tensorrt_model_directory"]);
        SMF reference(gamma,length,beta2,step);
        SMFTensorRT inference(gamma,length,beta2,step,(model_directory / (name + ".engine")).string());
        OpticalOutputs expected, actual;
        if (inference_only)
        {
            const double milliseconds = measure(inference,actual);
            const OpticalField::Polarization &result = actual.at("out").polarization();
            const double energy_error = std::abs(result.squaredNorm() - field.polarization().squaredNorm()) /
                field.polarization().squaredNorm();
            std::cout << "[TensorRT BENCH] N=" << field.basic_info().sample_size << " iterations=" << iterations
                      << " tensorrt_ms=" << milliseconds << " finite=" << result.allFinite()
                      << " energy_relative_change=" << energy_error << std::endl;
            if (!result.allFinite())
            {
                return 1;
            }
            continue;
        }
        const double reference_ms = measure(reference,expected);
        const double tensorrt_ms = measure(inference,actual);
        const OpticalField::Polarization &expected_field = expected.at("out").polarization();
        const OpticalField::Polarization &actual_field = actual.at("out").polarization();
        const double field_error = (actual_field - expected_field).norm() / expected_field.norm();
        const double energy_error = std::abs(actual_field.squaredNorm() - expected_field.squaredNorm()) / expected_field.squaredNorm();
        std::cout << std::setprecision(8) << "[TensorRT BENCH] N=" << field.basic_info().sample_size
                  << " iterations=" << iterations << " fft_ms=" << reference_ms << " tensorrt_ms=" << tensorrt_ms
                  << " speedup=" << reference_ms / tensorrt_ms
                  << " complex_field_relative_error=" << field_error << " energy_relative_error=" << energy_error << std::endl;
        if (!std::isfinite(field_error) || field_error > 0.05 || energy_error > 0.05)
        {
            return 1;
        }
        if (compare_openvino)
        {
            const std::filesystem::path directory = config_path.parent_path() / static_cast<std::string>(settings["openvino_model_directory"]);
            SMFOpenVINO openvino(gamma,length,beta2,step,(directory / (name + ".xml")).string(),
                                static_cast<std::string>(settings["openvino_device"]));
            OpticalOutputs output;
            const double openvino_ms = measure(openvino,output);
            std::cout << "[TensorRT BENCH] openvino_ms=" << openvino_ms
                      << " openvino_to_tensorrt_speedup=" << openvino_ms / tensorrt_ms << std::endl;
        }
    }
    return 0;
}
