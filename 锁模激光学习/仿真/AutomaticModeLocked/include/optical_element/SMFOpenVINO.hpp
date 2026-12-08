#pragma once
#include "OpticalElement.hpp"
#include "profiling/TimingRecorder.hpp"
#include <openvino/openvino.hpp>
#include <string>

//整根SMF使用一次OpenVINO推理，模型内部包含分段色散和Kerr。
class SMFOpenVINO : public OpticalElement
{
public:
    static void prepare_models(const std::string &config_path);//启动时检查配置，只重新导出不匹配的模型
    SMFOpenVINO(double gamma_per_w_m, double length_m, double beta2_ps2_per_km, double step_length_m,
                const std::string &model_path, const std::string &device, bool profiling_enabled = false,
                double report_interval_ms = 2000.0);
    OpticalOutputs propagate(const OpticalInputs &input_optical_fields) override;
private:
    ov::Core m_core;
    ov::CompiledModel m_compiled_model;
    ov::InferRequest m_infer_request;
    std::size_t m_sample_size;
    double m_sample_stride_fs;
    TimingRecorder m_timings;
};
