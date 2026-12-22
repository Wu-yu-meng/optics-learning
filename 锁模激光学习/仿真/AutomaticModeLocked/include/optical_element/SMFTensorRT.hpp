#pragma once
#include "OpticalElement.hpp"
#include "profiling/TimingRecorder.hpp"
#include <memory>
#include <string>

//整根SMF使用一次TensorRT推理，FFT和全部Kerr分段都在GPU上完成。
class SMFTensorRT : public OpticalElement
{
public:
    static void prepare_models(const std::string &config_path);//配置变化时重新构建，否则复用引擎
    SMFTensorRT(double gamma_per_w_m, double length_m, double beta2_ps2_per_km, double step_length_m,
                const std::string &model_path, bool profiling_enabled = false, double report_interval_ms = 2000.0, bool cuda_graph = true);
    ~SMFTensorRT() override;
    OpticalOutputs propagate(const OpticalInputs &input_optical_fields) override;
private:
    struct Runtime;
    std::unique_ptr<Runtime> m_runtime;
    std::size_t m_sample_size;
    double m_sample_stride_fs;
    TimingRecorder m_timings;
};
