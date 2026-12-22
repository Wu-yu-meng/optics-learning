#include "optical_element/EDFTensorRT.hpp"
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

extern "C" bool initEdfTensorRTPlugin();
namespace
{
void check(cudaError_t error)
{
    if (error != cudaSuccess) throw std::runtime_error("[EDFTensorRT] " + std::string(cudaGetErrorString(error)));
}
class Logger : public nvinfer1::ILogger
{
    void log(Severity severity, const char *message) noexcept override
    { if (severity <= Severity::kWARNING) std::cerr << "[EDF TensorRT] " << message << '\n'; }
};
}

struct EDFTensorRT::Runtime
{
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::array<void*,5> device{};
    std::array<void*,5> host{};
    std::array<std::size_t,5> bytes{};
    cudaStream_t stream=nullptr;
    cudaGraphExec_t graph=nullptr;
    bool use_graph=true, graph_attempted=false;
    bool gpu_noise=true;
    void enqueue()
    {
        for (int i=0;i<3;++i)
            if (i!=1 || !gpu_noise) check(cudaMemcpyAsync(device[i],host[i],bytes[i],cudaMemcpyHostToDevice,stream));
        if (!context->enqueueV3(stream)) throw std::runtime_error("[EDFTensorRT]推理失败");
        for (int i=3;i<5;++i) check(cudaMemcpyAsync(host[i],device[i],bytes[i],cudaMemcpyDeviceToHost,stream));
    }
    void infer()
    {
        if (use_graph && !graph_attempted)
        {
            graph_attempted=true;
            // 增益是显式输入，预热和捕获重复读取同一状态，不额外推进一圈增益。
            enqueue(); check(cudaStreamSynchronize(stream));
            cudaGraph_t captured=nullptr;
            auto status=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
            bool successful=true;
            if (status==cudaSuccess)
            {
                try { enqueue(); } catch (...) { successful=false; }
                status=cudaStreamEndCapture(stream,&captured);
            }
            if (status==cudaSuccess && captured && successful) status=cudaGraphInstantiate(&graph,captured,0);
            if (captured) cudaGraphDestroy(captured);
            if (graph) std::cout << "[EDFTensorRT] CUDA Graph enabled\n";
            else { cudaGetLastError(); std::cerr << "[EDFTensorRT]使用常规 TensorRT 提交\n"; }
        }
        if (graph) check(cudaGraphLaunch(graph,stream)); else enqueue();
        check(cudaStreamSynchronize(stream));
    }
    ~Runtime()
    {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        for (void *pointer:device) cudaFree(pointer);
        for (void *pointer:host) cudaFreeHost(pointer);
        if (stream) cudaStreamDestroy(stream);
    }
};

void EDFTensorRT::prepare_models(const std::string &config_path)
{
    std::array<std::string,7> arguments{{SMF_TENSORRT_PYTHON,EDF_TENSORRT_EXPORT_SCRIPT,
        "--config",config_path,"--plugin",EDF_TENSORRT_PLUGIN_PATH,"--ensure"}};
    std::array<char*,8> pointers{};
    for (std::size_t i=0;i<arguments.size();++i) pointers[i]=arguments[i].data();
    pid_t process;
    int error=posix_spawn(&process,arguments[0].c_str(),nullptr,nullptr,pointers.data(),environ);
    if (error) throw std::runtime_error("[EDFTensorRT]无法启动导出脚本：" + std::string(std::strerror(error)));
    int status=0;
    while (waitpid(process,&status,0)==-1)
        if (errno!=EINTR) throw std::runtime_error("[EDFTensorRT]等待模型构建失败");
    if (!WIFEXITED(status) || WEXITSTATUS(status)!=0) throw std::runtime_error("[EDFTensorRT]引擎构建失败");
}

EDFTensorRT::EDFTensorRT(const std::string &model_path,const std::array<double,7> &parameters,
    bool profiling,double report_interval_ms,bool cuda_graph,bool gpu_noise)
    : m_runtime(std::make_unique<Runtime>()),m_gpu_noise(gpu_noise),m_timings("EDF.TensorRT."+std::filesystem::path(model_path).stem().string(),profiling,report_interval_ms)
{
    cv::FileStorage metadata(std::filesystem::path(model_path).replace_extension(".json").string(),cv::FileStorage::READ);
    std::array<std::string,7> keys{{"g_0_per_m","saturation_energy_pj","length_m","gain_bandwidth_thz","gain_recovery_time_s","time_dependent_gain_per_m","noise_bandwidth_thz"}};
    for (std::size_t i=0;i<keys.size();++i)
        if (static_cast<double>(metadata[keys[i]])!=parameters[i]) throw std::runtime_error("[EDFTensorRT]模型参数不同："+keys[i]);
    m_sample_size=static_cast<std::size_t>(static_cast<double>(metadata["sample_size"]));
    m_sample_stride_fs=static_cast<double>(metadata["sample_stride_fs"]);
    check(cudaSetDevice(0));
    if (!initEdfTensorRTPlugin()) throw std::runtime_error("[EDFTensorRT]插件注册失败");
    m_runtime->runtime.reset(nvinfer1::createInferRuntime(m_runtime->logger));
    std::ifstream file(model_path,std::ios::binary);
    std::vector<char> serialized((std::istreambuf_iterator<char>(file)),std::istreambuf_iterator<char>());
    m_runtime->engine.reset(m_runtime->runtime->deserializeCudaEngine(serialized.data(),serialized.size()));
    if (!m_runtime->engine) throw std::runtime_error("[EDFTensorRT]模型反序列化失败");
    m_runtime->context.reset(m_runtime->engine->createExecutionContext());
    if (!m_runtime->context) throw std::runtime_error("[EDFTensorRT]执行上下文创建失败");
    check(cudaStreamCreate(&m_runtime->stream));
    m_runtime->use_graph=cuda_graph;
    m_runtime->gpu_noise=gpu_noise;
    m_runtime->bytes={4*m_sample_size*sizeof(float),4*m_sample_size*sizeof(float),5*sizeof(double),4*m_sample_size*sizeof(float),5*sizeof(double)};
    std::array<const char*,5> names{{"optical_field","ase_spectrum","gain_state","propagated_field","next_gain_state"}};
    for (std::size_t i=0;i<names.size();++i)
    {
        check(cudaMalloc(&m_runtime->device[i],m_runtime->bytes[i]));
        check(cudaMallocHost(&m_runtime->host[i],m_runtime->bytes[i]));
        if (!m_runtime->context->setTensorAddress(names[i],m_runtime->device[i])) throw std::runtime_error("[EDFTensorRT]无法绑定推理张量");
    }
    std::cout << "[EDFTensorRT] " << model_path << "，CUDA:0，FP32 光场/FP64 增益，N=" << m_sample_size
              << "，噪声=" << (gpu_noise ? "GPU cuRAND Philox" : "CPU MT19937") << "，整段 EDF 一次推理\n";
}

EDFTensorRT::~EDFTensorRT()=default;

OpticalOutputs EDFTensorRT::propagate(const OpticalField &input,const cv::Mat *noise,double noise_scale,double &gain_state,
    std::uint64_t seed,std::uint64_t &iteration,double noise_energy_pj)
{
    auto started=TimingRecorder::Clock::now();
    if (input.polarization().cols()!=static_cast<Eigen::Index>(m_sample_size) || input.basic_info().sample_stride!=m_sample_stride_fs)
        throw std::runtime_error("[EDFTensorRT]输入采样网格与模型不同，请重新构建引擎");
    auto *field=static_cast<float*>(m_runtime->host[0]);
    auto *ase=static_cast<float*>(m_runtime->host[1]);
    const cv::Vec2d *nx=noise ? noise->ptr<cv::Vec2d>(0) : nullptr;
    const cv::Vec2d *ny=noise ? noise->ptr<cv::Vec2d>(1) : nullptr;
    int blocks=static_cast<int>((m_sample_size+4095)/4096);
    cv::parallel_for_(cv::Range(0,blocks),[&](const cv::Range &range)
    {
        auto end=std::min(m_sample_size,std::size_t(range.end)*4096);
        for (std::size_t i=std::size_t(range.start)*4096;i<end;++i)
        {
            field[i]=float(input.polarization()(0,i).real());
            field[m_sample_size+i]=float(input.polarization()(0,i).imag());
            field[2*m_sample_size+i]=float(input.polarization()(1,i).real());
            field[3*m_sample_size+i]=float(input.polarization()(1,i).imag());
            if (!m_gpu_noise)
            {
                ase[i]=nx ? float(nx[i][0]*noise_scale) : 0.0f;
                ase[m_sample_size+i]=nx ? float(nx[i][1]*noise_scale) : 0.0f;
                ase[2*m_sample_size+i]=ny ? float(ny[i][0]*noise_scale) : 0.0f;
                ase[3*m_sample_size+i]=ny ? float(ny[i][1]*noise_scale) : 0.0f;
            }
        }
    });
    std::memcpy(m_runtime->host[2],&gain_state,sizeof(double));
    // 状态包只做原始字节传递：增益、种子、圈计数、目标噪声能量和生成方式。
    auto *state=static_cast<std::uint64_t*>(m_runtime->host[2]);
    state[1]=seed;state[2]=iteration;state[4]=m_gpu_noise;
    double energy_j=noise_energy_pj*1e-12;
    std::memcpy(state+3,&energy_j,sizeof(double));
    auto packed=TimingRecorder::Clock::now();
    m_runtime->infer();
    auto inferred=TimingRecorder::Clock::now();
    std::memcpy(&gain_state,m_runtime->host[4],sizeof(double));
    iteration=static_cast<std::uint64_t*>(m_runtime->host[4])[2];
    auto *result=static_cast<float*>(m_runtime->host[3]);
    OpticalField::Polarization output(2,static_cast<Eigen::Index>(m_sample_size));
    cv::parallel_for_(cv::Range(0,blocks),[&](const cv::Range &range)
    {
        auto end=std::min(m_sample_size,std::size_t(range.end)*4096);
        for (std::size_t i=std::size_t(range.start)*4096;i<end;++i)
        {
            output(0,i)={result[i],result[m_sample_size+i]};
            output(1,i)={result[2*m_sample_size+i],result[3*m_sample_size+i]};
        }
    });
    OpticalOutputs outputs;
    outputs.emplace("out",OpticalField(std::move(output),input.basic_info()));
    auto finished=TimingRecorder::Clock::now();
    m_timings.add("pack_field_and_noise",started,packed);
    m_timings.add("infer_and_transfer",packed,inferred);
    m_timings.add("unpack",inferred,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample();
    return outputs;
}
