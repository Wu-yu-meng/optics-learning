#include "construction/InitOpticalField.hpp"
#include "json/ReJson.hpp"
#include "optical_element/SMF.hpp"
#include "optical_element/SMFOpenVINO.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>

//只执行数值传播，不创建UI，不打开串口或连接实验仪器。
int main(int argc, char **argv)
{
    const int iterations = argc > 1 ? std::stoi(argv[1]) : 1;
    if (iterations < 1)
    {
        throw std::invalid_argument("迭代数必须大于0");
    }
    const std::filesystem::path project_directory = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    const std::filesystem::path config_path = project_directory / "config/config.json";
    ReJson config(config_path.string());
    const cv::FileNode basic_config = config.config_["basic_config"];
    const cv::FileNode smf_config = basic_config["SMF"];
    SMFOpenVINO::prepare_models(config_path.string());
    const OpticalField input = init_gauss_optical_field(basic_config);
    const OpticalInputs inputs{{"in",std::cref(input)}};
    const double sample_stride_fs = input.basic_info().sample_stride;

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
        const double step = static_cast<double>(smf_config["step_length_m"]);
        const std::filesystem::path model_directory = config_path.parent_path() /
            static_cast<std::string>(smf_config["openvino_model_directory"]);
        const std::string name = static_cast<std::string>(element["name"]);
        SMF reference(gamma,length,beta2,step);
        const std::chrono::steady_clock::time_point initialization_start = std::chrono::steady_clock::now();
        SMFOpenVINO inference(gamma,length,beta2,step,(model_directory / (name + ".xml")).string(),
                             static_cast<std::string>(smf_config["openvino_device"]));
        const double initialization_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - initialization_start).count();

        //预热后计时，包含C++输入打包、单次推理、输出重组和原FFT路径的数据复制。
        std::cout << "[SMF BENCH] 模型初始化=" << initialization_ms << " ms，正在预热" << std::endl;
        reference.propagate(inputs);
        std::cout << "[SMF BENCH] 原FFT预热完成，正在预热OpenVINO" << std::endl;
        inference.propagate(inputs);
        std::cout << "[SMF BENCH] 预热完成，开始计时" << std::endl;
        OpticalOutputs expected;
        OpticalOutputs actual;
        std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        for (int index = 0; index < iterations; ++index)
        {
            expected = reference.propagate(inputs);
        }
        const double fft_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - started).count() / iterations;
        started = std::chrono::steady_clock::now();
        for (int index = 0; index < iterations; ++index)
        {
            actual = inference.propagate(inputs);
        }
        const double openvino_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - started).count() / iterations;

        const OpticalField::Polarization &expected_field = expected.at("out").polarization();
        const OpticalField::Polarization &actual_field = actual.at("out").polarization();
        const double field_error = (actual_field - expected_field).norm() / expected_field.norm();
        const double expected_energy = expected_field.squaredNorm();
        const double energy_error = std::abs(actual_field.squaredNorm() - expected_energy) / expected_energy;
        std::cout << std::setprecision(8)
                  << "[SMF BENCH] samples=" << input.basic_info().sample_size << " iterations=" << iterations
                  << " fft_ms=" << fft_ms << " openvino_ms=" << openvino_ms << " speedup=" << fft_ms / openvino_ms
                  << " complex_field_relative_error=" << field_error << " energy_relative_error=" << energy_error
                  << " output_energy_pj=" << actual_field.squaredNorm() * sample_stride_fs * 1.0e-3 << std::endl;
    }
    return 0;
}
