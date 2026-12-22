#include "optical_element/SMFTensorRT.hpp"
#include <NvInferRuntime.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <openvino/core/type/float16.hpp>
#include <opencv2/core/persistence.hpp>
#include <opencv2/core.hpp>
#include <array>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace
{
void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error("[SMFTensorRT]CUDA失败：" + std::string(cudaGetErrorString(status)));
    }
}

class TensorRTLogger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char *message) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << "[TensorRT] " << message << std::endl;
        }
    }
};
}

struct SMFTensorRT::Runtime
{
    TensorRTLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    void *device_input = nullptr;
    void *device_output = nullptr;
    ov::float16 *host_input = nullptr;
    ov::float16 *host_output = nullptr;
    std::size_t bytes = 0;
    bool use_graph = true;
    bool graph_attempted = false;
    cudaGraphExec_t graph_exec = nullptr;
    void enqueue()
    {
        check_cuda(cudaMemcpyAsync(device_input,host_input,bytes,cudaMemcpyHostToDevice,stream));
        if (!context->enqueueV3(stream)) throw std::runtime_error("[SMFTensorRT]推理失败");
        check_cuda(cudaMemcpyAsync(host_output,device_output,bytes,cudaMemcpyDeviceToHost,stream));
    }
    void infer()
    {
        if (use_graph && !graph_attempted)
        {
            graph_attempted = true;
            // Prime lazy cuFFT/TRT resources before recording the fixed-shape execution.
            enqueue();check_cuda(cudaStreamSynchronize(stream));
            cudaGraph_t graph = nullptr;
            bool captured = true;
            auto status = cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
            if (status == cudaSuccess)
            {
                try {enqueue();} catch (...) {captured=false;}
                status = cudaStreamEndCapture(stream,&graph);
            }
            if (status == cudaSuccess && graph && captured)
                status = cudaGraphInstantiate(&graph_exec,graph,0);
            if (graph) cudaGraphDestroy(graph);
            if (graph_exec) std::cout << "[SMFTensorRT] CUDA Graph enabled" << std::endl;
            if (status != cudaSuccess || !graph_exec)
            {
                cudaGetLastError();
                std::cerr << "[SMFTensorRT]CUDA Graph不可用，使用常规提交" << std::endl;
            }
        }
        if (graph_exec) check_cuda(cudaGraphLaunch(graph_exec,stream));
        else enqueue();
        check_cuda(cudaStreamSynchronize(stream));
    }

    ~Runtime()
    {
        if (stream != nullptr)
        {
            cudaStreamSynchronize(stream);
        }
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        cudaFree(device_input);
        cudaFree(device_output);
        cudaFreeHost(host_input);
        cudaFreeHost(host_output);
        if (stream != nullptr)
        {
            cudaStreamDestroy(stream);
        }
    }
};

void SMFTensorRT::prepare_models(const std::string &config_path)
{
    //只在构造腔时检查模型，传播过程中不调用Python。
    std::array<std::string,5> arguments{{SMF_TENSORRT_PYTHON,SMF_TENSORRT_EXPORT_SCRIPT,"--config",config_path,"--ensure"}};
    std::array<char *,6> pointers{};
    for (std::size_t index = 0; index < arguments.size(); ++index)
    {
        pointers[index] = arguments[index].data();
    }
    pid_t process;
    const int error = ::posix_spawn(&process,arguments.front().c_str(),nullptr,nullptr,pointers.data(),environ);
    if (error != 0)
    {
        throw std::runtime_error("[SMFTensorRT]无法启动导出脚本：" + std::string(std::strerror(error)));
    }
    int status;
    while (::waitpid(process,&status,0) == -1)
    {
        if (errno != EINTR)
        {
            throw std::runtime_error("[SMFTensorRT]等待引擎构建失败");
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
    {
        throw std::runtime_error("[SMFTensorRT]引擎构建失败，请检查上方脚本输出");
    }
}

SMFTensorRT::SMFTensorRT(double gamma_per_w_m, double length_m, double beta2_ps2_per_km, double step_length_m,
                       const std::string &model_path, bool profiling_enabled, double report_interval_ms, bool cuda_graph)
    : m_runtime(std::make_unique<Runtime>()),
      m_timings("SMF.TensorRT." + std::filesystem::path(model_path).stem().string(),profiling_enabled,report_interval_ms)
{
    const cv::FileStorage metadata(std::filesystem::path(model_path).replace_extension(".json").string(),cv::FileStorage::READ);
    const std::array<std::pair<std::string,double>,4> parameters{{
        {"gamma_per_w_m",gamma_per_w_m},{"length_m",length_m},
        {"beta2_ps2_per_km",beta2_ps2_per_km},{"step_length_m",step_length_m}
    }};
    for (const std::pair<std::string,double> &parameter : parameters)
    {
        if (static_cast<double>(metadata[parameter.first]) != parameter.second)
        {
            throw std::runtime_error("[SMFTensorRT]引擎与配置的" + parameter.first + "不同，请重新导出");
        }
    }
    m_sample_size = static_cast<std::size_t>(static_cast<double>(metadata["sample_size"]));
    m_sample_stride_fs = static_cast<double>(metadata["sample_stride_fs"]);
    m_runtime->use_graph = cuda_graph;
    check_cuda(cudaSetDevice(0));
    if (!initLibNvInferPlugins(&m_runtime->logger,""))
    {
        throw std::runtime_error("[SMFTensorRT]无法注册cuFFT插件");
    }
    m_runtime->runtime.reset(nvinfer1::createInferRuntime(m_runtime->logger));
    std::ifstream model(model_path,std::ios::binary);
    const std::vector<char> serialized((std::istreambuf_iterator<char>(model)),std::istreambuf_iterator<char>());
    m_runtime->engine.reset(m_runtime->runtime->deserializeCudaEngine(serialized.data(),serialized.size()));
    if (!m_runtime->engine)
    {
        throw std::runtime_error("[SMFTensorRT]无法读取引擎，请按本机TensorRT版本和GPU重新构建");
    }
    const nvinfer1::Dims shape = m_runtime->engine->getTensorShape("optical_field");
    if (shape.nbDims != 3 || shape.d[0] != 1 || shape.d[1] != 4 || shape.d[2] != static_cast<int64_t>(m_sample_size) ||
        m_runtime->engine->getTensorDataType("optical_field") != nvinfer1::DataType::kHALF ||
        m_runtime->engine->getTensorDataType("propagated_field") != nvinfer1::DataType::kHALF)
    {
        throw std::runtime_error("[SMFTensorRT]引擎输入输出与FP16采样网格不符");
    }
    m_runtime->context.reset(m_runtime->engine->createExecutionContext());
    m_runtime->bytes = 4 * m_sample_size * sizeof(ov::float16);
    check_cuda(cudaStreamCreate(&m_runtime->stream));
    check_cuda(cudaMalloc(&m_runtime->device_input,m_runtime->bytes));
    check_cuda(cudaMalloc(&m_runtime->device_output,m_runtime->bytes));
    check_cuda(cudaMallocHost(reinterpret_cast<void **>(&m_runtime->host_input),m_runtime->bytes));
    check_cuda(cudaMallocHost(reinterpret_cast<void **>(&m_runtime->host_output),m_runtime->bytes));
    if (!m_runtime->context || !m_runtime->context->setTensorAddress("optical_field",m_runtime->device_input) ||
        !m_runtime->context->setTensorAddress("propagated_field",m_runtime->device_output))
    {
        throw std::runtime_error("[SMFTensorRT]无法初始化推理缓冲区");
    }
    const std::string fft_precision = static_cast<std::string>(metadata["fft_compute_precision"]);
    std::cout << "[SMFTensorRT] " << model_path << "，设备=CUDA:0，FP16时域/" << fft_precision << " cuFFT，点数="
              << m_sample_size << "，整根SMF一次推理" << std::endl;
}

SMFTensorRT::~SMFTensorRT() = default;

OpticalOutputs SMFTensorRT::propagate(const OpticalInputs &input_optical_fields)
{
    const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
    const OpticalField &input = input_optical_fields.at("in").get();
    if (static_cast<std::size_t>(input.polarization().cols()) != m_sample_size || input.basic_info().sample_stride != m_sample_stride_fs)
    {
        throw std::runtime_error("[SMFTensorRT]运行中采样网格变化，请按新配置重新启动仿真");
    }
    //锁页缓冲区和设备缓冲区均复用，通道顺序为Re(X)、Im(X)、Re(Y)、Im(Y)。
    const int blocks=static_cast<int>((m_sample_size+4095)/4096);
    cv::parallel_for_(cv::Range(0,blocks),[&](const cv::Range &range)
    {
        const std::size_t end=std::min(m_sample_size,static_cast<std::size_t>(range.end)*4096);
        for (std::size_t index=static_cast<std::size_t>(range.start)*4096;index<end;++index)
        {
        m_runtime->host_input[index] = ov::float16(static_cast<float>(input.polarization()(0,index).real()));
        m_runtime->host_input[m_sample_size + index] = ov::float16(static_cast<float>(input.polarization()(0,index).imag()));
        m_runtime->host_input[2 * m_sample_size + index] = ov::float16(static_cast<float>(input.polarization()(1,index).real()));
        m_runtime->host_input[3 * m_sample_size + index] = ov::float16(static_cast<float>(input.polarization()(1,index).imag()));
        }
    });
    const TimingRecorder::Clock::time_point packed = TimingRecorder::Clock::now();
    m_runtime->infer();
    const TimingRecorder::Clock::time_point inferred = TimingRecorder::Clock::now();
    OpticalField::Polarization polarization(2,static_cast<Eigen::Index>(m_sample_size));
    cv::parallel_for_(cv::Range(0,blocks),[&](const cv::Range &range)
    {
        const std::size_t end=std::min(m_sample_size,static_cast<std::size_t>(range.end)*4096);
        for (std::size_t index=static_cast<std::size_t>(range.start)*4096;index<end;++index)
        {
        polarization(0,index) = std::complex<double>(static_cast<float>(m_runtime->host_output[index]),
            static_cast<float>(m_runtime->host_output[m_sample_size + index]));
        polarization(1,index) = std::complex<double>(static_cast<float>(m_runtime->host_output[2 * m_sample_size + index]),
            static_cast<float>(m_runtime->host_output[3 * m_sample_size + index]));
        }
    });
    OpticalOutputs outputs;
    outputs.emplace("out",OpticalField(std::move(polarization),input.basic_info()));
    const TimingRecorder::Clock::time_point finished = TimingRecorder::Clock::now();
    m_timings.add("pack",started,packed);
    m_timings.add("infer_and_transfer",packed,inferred);
    m_timings.add("unpack",inferred,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample();
    return outputs;
}
