#include "EDFReference.hpp"
#include "construction/InitOpticalField.hpp"
#include "json/ReJson.hpp"
#include "optical_element/EDF.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
OpticalField make_input(Eigen::Index sample_size, double stride_fs, bool zero = false)
{
    OpticalField::Polarization field(2,sample_size);
    for (Eigen::Index index = 0; index < sample_size; ++index)
    {
        const double time_fs = static_cast<double>(index - sample_size / 2) * stride_fs;
        const double amplitude = zero ? 0.0 : std::exp(-2.0 * std::log(2.0) * std::pow(time_fs / 100.0,2));
        const std::complex<double> background = zero ? std::complex<double>{} : std::polar(0.02,0.003 * time_fs);
        field(0,index) = std::polar(amplitude,0.0001 * time_fs * time_fs) + background;
        field(1,index) = std::polar(0.6 * amplitude,0.7 - 0.00005 * time_fs * time_fs) + background * 0.3;
    }
    return OpticalField(std::move(field),{193.414,1550.0,stride_fs,static_cast<std::size_t>(sample_size),
                                        -static_cast<double>(sample_size / 2) * stride_fs});
}

double difference(const OpticalField &expected, const OpticalField &actual)
{
    if (!actual.polarization().allFinite())
    {
        throw std::runtime_error("[EDF CHECK]输出含有非有限值");
    }
    return (actual.polarization() - expected.polarization()).norm() /
        std::max(expected.polarization().norm(),1.0e-300);
}

void compare_case(double recovery_time_s, double noise_energy_pj)
{
    EDFReference reference(0.4,100.0,1.0,4.0,noise_energy_pj,20261018,10.0,recovery_time_s,2.94e-8);
    EDF optimized(0.4,100.0,1.0,4.0,noise_energy_pj,20261018,10.0,recovery_time_s,2.94e-8);
    const std::vector<std::pair<Eigen::Index,double>> grids{{513,5.0},{4096,5.0},{4096,2.5},{1024,5.0}};
    double maximum_error = 0.0;
    for (const std::pair<Eigen::Index,double> &grid : grids)
    {
        const OpticalField input = make_input(grid.first,grid.second);
        const OpticalInputs inputs{{"in",std::cref(input)}};
        for (int pass = 0; pass < 3; ++pass)
        {
            const OpticalOutputs expected = reference.propagate(inputs);
            const OpticalOutputs actual = optimized.propagate(inputs);
            maximum_error = std::max(maximum_error,difference(expected.at("out"),actual.at("out")));
        }
    }
    reference.reset_noise();
    optimized.reset_noise();
    OpticalField expected_field = make_input(4096,5.0);
    OpticalField actual_field = expected_field;
    for (int pass = 0; pass < 20; ++pass)
    {
        OpticalOutputs expected = reference.propagate({{"in",std::cref(expected_field)}});
        OpticalOutputs actual = optimized.propagate({{"in",std::cref(actual_field)}});
        expected_field = std::move(expected.at("out"));
        actual_field = std::move(actual.at("out"));
        maximum_error = std::max(maximum_error,difference(expected_field,actual_field));
    }
    std::cout << "[EDF CHECK] recovery_s=" << recovery_time_s << " noise_pj=" << noise_energy_pj
              << " max_relative_field_error=" << maximum_error << std::endl;
    if (maximum_error > 1.0e-12)
    {
        throw std::runtime_error("[EDF CHECK]与优化前实现的偏差超过1e-12");
    }
}

void verify()
{
    compare_case(0.0,0.0);
    compare_case(0.0,1.0e-6);
    compare_case(5.0e-6,0.0);
    compare_case(5.0e-6,1.0e-6);
    const OpticalField input = make_input(4096,5.0,true);
    EDF noise_only(0.0,100.0,1.0,4.0,1.0e-6,20261018,10.0);
    const OpticalOutputs first = noise_only.propagate({{"in",std::cref(input)}});
    const double energy_pj = first.at("out").polarization().squaredNorm() * input.basic_info().sample_stride * 1.0e-3;
    noise_only.reset_noise();
    const OpticalOutputs reset = noise_only.propagate({{"in",std::cref(input)}});
    const double reset_error = difference(first.at("out"),reset.at("out"));
    std::cout << "[EDF CHECK] noise_only_energy_pj=" << energy_pj << " reset_error=" << reset_error << std::endl;
    if (std::abs(energy_pj / 1.0e-6 - 1.0) > 1.0e-12 || reset_error > 1.0e-12)
    {
        throw std::runtime_error("[EDF CHECK]噪声总能量或随机种子重置不正确");
    }
}
}

//只比较CPU EDF，不构造光学腔，不连接实验设备，也不运行SMF。
int main(int argc, char **argv)
{
    verify();
    const std::filesystem::path project = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    const std::string config_path = argc > 1 ? argv[1] : (project / "config/config.json").string();
    const int iterations = argc > 2 ? std::stoi(argv[2]) : 10;
    if (iterations < 1)
    {
        throw std::invalid_argument("迭代次数必须为正");
    }
    ReJson config(config_path);
    const cv::FileNode basic = config.config_["basic_config"];
    const OpticalField input = init_gauss_optical_field(basic);
    const OpticalInputs inputs{{"in",std::cref(input)}};
    for (const cv::FileNode &element : config.config_["elements"])
    {
        if (static_cast<std::string>(element["type"]) != "EDF")
        {
            continue;
        }
        const cv::FileNode p = element["parameters"];
        const double gain = static_cast<double>(p["g_0_per_m"]), saturation = static_cast<double>(p["saturation_energy_pj"]);
        const double length = static_cast<double>(p["length_m"]), bandwidth = static_cast<double>(p["gain_bandwidth_thz"]);
        const double noise = static_cast<double>(p["noise_energy_pj_per_pass"]), noise_bandwidth = static_cast<double>(p["noise_bandwidth_thz"]);
        const std::uint64_t seed = static_cast<std::uint64_t>(static_cast<double>(p["random_seed"]));
        const double recovery = p["gain_recovery_time_s"].empty() ? 0.0 : static_cast<double>(p["gain_recovery_time_s"]);
        const double round_trip = basic["round_trip_time_s"].empty() ? 0.0 : static_cast<double>(basic["round_trip_time_s"]);
        EDFReference reference(gain,saturation,length,bandwidth,noise,seed,noise_bandwidth,recovery,round_trip);
        EDF optimized(gain,saturation,length,bandwidth,noise,seed,noise_bandwidth,recovery,round_trip);
        reference.propagate(inputs);
        optimized.propagate(inputs);
        OpticalOutputs expected, actual;
        double reference_ms = 0.0, optimized_ms = 0.0, maximum_error = 0.0;
        for (int iteration = 0; iteration < iterations; ++iteration)
        {
            std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
            expected = reference.propagate(inputs);
            reference_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - started).count();
            started = std::chrono::steady_clock::now();
            actual = optimized.propagate(inputs);
            optimized_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - started).count();
            maximum_error = std::max(maximum_error,difference(expected.at("out"),actual.at("out")));
        }
        std::cout << "[EDF BENCH] N=" << input.basic_info().sample_size << " iterations=" << iterations
                  << " original_ms=" << reference_ms / iterations << " optimized_ms=" << optimized_ms / iterations
                  << " speedup=" << reference_ms / optimized_ms << " max_relative_field_error=" << maximum_error << std::endl;
        if (maximum_error > 1.0e-12)
        {
            throw std::runtime_error("[EDF BENCH]与原实现不一致");
        }
    }
}
