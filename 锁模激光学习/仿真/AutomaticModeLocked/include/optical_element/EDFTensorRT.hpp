#pragma once
#include "OpticalElement.hpp"
#include "profiling/TimingRecorder.hpp"
#include <memory>
#include <array>
#include <cstdint>
#include <opencv2/core.hpp>

// 独立 EDF 推理后端。光场通过标准器件接口传递，动态增益作为显式输入输出保存。
class EDFTensorRT
{
public:
    static void prepare_models(const std::string &config_path);
    EDFTensorRT(const std::string &model_path, const std::array<double,7> &parameters,
                bool profiling, double report_interval_ms, bool cuda_graph, bool gpu_noise);
    ~EDFTensorRT();
    OpticalOutputs propagate(const OpticalField &input, const cv::Mat *noise, double noise_scale, double &gain_state,
                             std::uint64_t seed, std::uint64_t &iteration, double noise_energy_pj);
    bool gpu_noise() const { return m_gpu_noise; }
private:
    struct Runtime;
    std::unique_ptr<Runtime> m_runtime;
    std::size_t m_sample_size;
    double m_sample_stride_fs;
    bool m_gpu_noise;
    TimingRecorder m_timings;
};
