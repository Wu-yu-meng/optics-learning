#include "optical_element/SMFOpenVINO.hpp"
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

void SMFOpenVINO::prepare_models(const std::string &config_path)
{
    //只在构造腔时调用；通过独立参数启动脚本，路径包含空格时也不经过shell解释。
    std::array<std::string,5> arguments{{SMF_EXPORT_PYTHON,SMF_EXPORT_SCRIPT,"--config",config_path,"--ensure"}};
    std::array<char *,6> argument_pointers{};
    for (std::size_t index = 0; index < arguments.size(); ++index)
    {
        argument_pointers[index] = arguments[index].data();
    }
    pid_t process;
    const int error = ::posix_spawn(&process,arguments.front().c_str(),nullptr,nullptr,argument_pointers.data(),environ);
    if (error != 0)
    {
        throw std::runtime_error("[SMFOpenVINO]无法启动自动导出脚本：" + std::string(std::strerror(error)));
    }
    int status;
    while (::waitpid(process,&status,0) == -1)
    {
        if (errno != EINTR)
        {
            throw std::runtime_error("[SMFOpenVINO]等待自动导出脚本失败");
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
    {
        throw std::runtime_error("[SMFOpenVINO]自动导出失败，请检查上方脚本输出");
    }
}

SMFOpenVINO::SMFOpenVINO(double gamma_per_w_m, double length_m, double beta2_ps2_per_km, double step_length_m,
                       const std::string &model_path, const std::string &device, bool profiling_enabled, double report_interval_ms)
    : m_timings("SMF." + std::filesystem::path(model_path).stem().string(),profiling_enabled,report_interval_ms)
{
    //物理参数已固化到模型中，配置改变后需要重新导出。
    const std::shared_ptr<ov::Model> model = m_core.read_model(model_path);
    if (model->get_rt_info<std::string>("smf","dispersion") != "fft")
    {
        throw std::runtime_error("[SMFOpenVINO]需要FFT和Kerr计算图，请重新导出模型");
    }
    const std::array<std::pair<std::string,double>,4> parameters{{
        {"gamma_per_w_m",gamma_per_w_m},
        {"length_m",length_m},
        {"beta2_ps2_per_km",beta2_ps2_per_km},
        {"step_length_m",step_length_m}
    }};
    for (const std::pair<std::string,double> &parameter : parameters)
    {
        if (std::stod(model->get_rt_info<std::string>("smf",parameter.first)) != parameter.second)
        {
            throw std::runtime_error("[SMFOpenVINO]模型与配置的" + parameter.first + "不同，请重新导出模型");
        }
    }
    m_sample_size = std::stoull(model->get_rt_info<std::string>("smf","sample_size"));
    m_sample_stride_fs = std::stod(model->get_rt_info<std::string>("smf","sample_stride_fs"));

    //启动时编译一次，传播时复用推理请求和输入缓冲区。
    m_compiled_model = m_core.compile_model(model,device,
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
        ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY));
    m_infer_request = m_compiled_model.create_infer_request();
    std::cout << "[SMFOpenVINO] " << model_path << "，设备=" << device
              << "，精度=FP16时域/FP32频谱，色散=FFT/IFFT，点数=" << m_sample_size
              << "，整根SMF一次推理" << std::endl;
}

OpticalOutputs SMFOpenVINO::propagate(const OpticalInputs &input_optical_fields)
{
    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    const OpticalField &input_optical_field = input_optical_fields.at("in").get();
    const OpticalField::BasicInfo &basic_info = input_optical_field.basic_info();
    if (static_cast<std::size_t>(input_optical_field.polarization().cols()) != m_sample_size ||
        basic_info.sample_stride != m_sample_stride_fs)
    {
        throw std::runtime_error("[SMFOpenVINO]运行中采样网格变化：模型N=" + std::to_string(m_sample_size) +
            "、dt=" + std::to_string(m_sample_stride_fs) + "fs，输入N=" + std::to_string(input_optical_field.polarization().cols()) +
            "、dt=" + std::to_string(basic_info.sample_stride) + "fs，请按新配置重新启动仿真");
    }

    //模型输入为[1,4,N]，通道顺序是Re(X)、Im(X)、Re(Y)、Im(Y)。
    ov::Tensor input_tensor = m_infer_request.get_input_tensor();
    ov::float16 *input_data = input_tensor.data<ov::float16>();
    const OpticalField::Polarization &polarization = input_optical_field.polarization();
    for (std::size_t index = 0; index < m_sample_size; ++index)
    {
        input_data[index] = ov::float16(static_cast<float>(polarization(0,index).real()));
        input_data[m_sample_size + index] = ov::float16(static_cast<float>(polarization(0,index).imag()));
        input_data[2 * m_sample_size + index] = ov::float16(static_cast<float>(polarization(1,index).real()));
        input_data[3 * m_sample_size + index] = ov::float16(static_cast<float>(polarization(1,index).imag()));
    }

    //色散和Kerr的全部分段均在这一次推理中完成。
    const std::chrono::steady_clock::time_point packed = std::chrono::steady_clock::now();
    m_infer_request.infer();
    const std::chrono::steady_clock::time_point inferred = std::chrono::steady_clock::now();

    const ov::Tensor output_tensor = m_infer_request.get_output_tensor();
    const ov::float16 *output_data = output_tensor.data<const ov::float16>();
    OpticalField::Polarization output_polarization(2,static_cast<Eigen::Index>(m_sample_size));
    for (std::size_t index = 0; index < m_sample_size; ++index)
    {
        output_polarization(0,index) = std::complex<double>(
            static_cast<float>(output_data[index]),static_cast<float>(output_data[m_sample_size + index]));
        output_polarization(1,index) = std::complex<double>(
            static_cast<float>(output_data[2 * m_sample_size + index]),static_cast<float>(output_data[3 * m_sample_size + index]));
    }

    OpticalOutputs output_fields;
    output_fields.emplace("out",OpticalField(std::move(output_polarization),basic_info));
    const std::chrono::steady_clock::time_point finished = std::chrono::steady_clock::now();
    m_timings.add("pack",started,packed);
    m_timings.add("infer",packed,inferred);
    m_timings.add("unpack",inferred,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample();
    return output_fields;
}
