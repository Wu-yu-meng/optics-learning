// EDF 的 TensorRT V3 插件：CUB 处理时序增益，cuFFT 处理完整窗口的增益带宽。
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cub/cub.cuh>
#include <curand_kernel.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace edf_trt
{
using namespace nvinfer1;
constexpr char plugin_name[] = "OpticsEDF";
// 相位、能量和增益递推采用双精度；光场输入输出和 cuFFT 采用 FP32。
struct Parameters
{
    int n;
    // dt(fs)、g0、Esat(pJ)、长度(m)、带宽(THz)、恢复时间(s)、动态小信号增益。
    double values[8];//第八项是 ASE 噪声功率谱的半高全宽，单位 THz。
};
struct Affine { double a, b; };
struct Compose
{
    __host__ __device__ Affine operator()(Affine left, Affine right) const
    {
        // 先应用左侧的历史，再应用右侧的更新；这个复合运算满足结合律。
        return {right.a * left.a, right.a * left.b + right.b};
    }
};
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cufftResult status)
{
    if (status != CUFFT_SUCCESS) throw std::runtime_error("cuFFT 错误 " + std::to_string(status));
}
size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t(255); }

__global__ void coefficients(float const* field, double* power, Affine* coefficients,
    int64_t const* state, cufftComplex* noise, double* noise_energy, Parameters p)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    double x = field[i], xi = field[p.n + i], y = field[2 * p.n + i], yi = field[3 * p.n + i];
    double intensity = x*x + xi*xi + y*y + yi*yi;
    power[i] = intensity;
    if (p.values[5] > 0 && p.values[6] > 0)
    {
        double rate = 1.0 / p.values[5] + intensity / (p.values[2] * 1e-12);
        double change = -expm1(-rate * p.values[0] * 1e-15);
        double equilibrium = p.values[6] / (p.values[5] * rate);
        coefficients[i] = {1.0 - change, equilibrium * change};
    }
    else coefficients[i] = {1.0, 0.0};
    // 每个频点使用独立 Philox 子序列，以圈计数选择其中的一组四个高斯样本。
    // reset 重设种子和圈计数，CUDA Graph 预热不会额外消耗随机数。
    if (state[4] && reinterpret_cast<double const*>(state)[3]>0.0)
    {
        curandStatePhilox4_32_10_t random;
        curand_init(static_cast<unsigned long long>(state[1]),static_cast<unsigned long long>(i),
            4ULL*static_cast<unsigned long long>(state[2]),&random);
        float4 gaussian=curand_normal4(&random);
        int bin=i<(p.n+1)/2 ? i : i-p.n;
        double frequency=double(bin)*1000.0/(p.n*p.values[0]*p.values[7]);
        double amplitude=exp(-2.0*log(2.0)*frequency*frequency);
        noise[i]={float(gaussian.x*amplitude),float(gaussian.y*amplitude)};
        noise[p.n+i]={float(gaussian.z*amplitude),float(gaussian.w*amplitude)};
        noise_energy[i]=double(noise[i].x)*noise[i].x+double(noise[i].y)*noise[i].y
            +double(noise[p.n+i].x)*noise[p.n+i].x+double(noise[p.n+i].y)*noise[p.n+i].y;
    }
    else {noise[i]={0,0};noise[p.n+i]={0,0};noise_energy[i]=0;}
}

__global__ void apply_time_gain(float const* field, double const* initial, Affine const* prefix,
    double const* power, double* gain, cufftComplex* signal, Parameters p)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    double amplitude = 1.0;
    if (p.values[5] > 0 && p.values[6] > 0)
    {
        double before = i == 0 ? *initial : prefix[i-1].a * *initial + prefix[i-1].b;
        double rate = 1.0 / p.values[5] + power[i] / (p.values[2] * 1e-12);
        double response = rate * p.values[0] * 1e-15;
        double equilibrium = p.values[6] / (p.values[5] * rate);
        double average = equilibrium + (before - equilibrium) * (-expm1(-response)) / response;
        gain[i] = prefix[i].a * *initial + prefix[i].b;
        amplitude = exp(0.5 * average * p.values[3]);
    }
    else gain[i] = 0.0;
    signal[i] = {float(field[i] * amplitude), float(field[p.n+i] * amplitude)};
    signal[p.n+i] = {float(field[2*p.n+i] * amplitude), float(field[3*p.n+i] * amplitude)};
}

__global__ void apply_spectral_gain(cufftComplex* signal, float const* noise,
    double const* energy, double const* maximum, double const* initial,
    cufftComplex const* generated, double const* noise_energy, Parameters p)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    bool dynamic = p.values[5] > 0 && p.values[6] > 0;
    double gmax = dynamic ? fmax(*maximum, *initial) : 0.0;
    double g = p.values[1] * exp(-*energy * p.values[0] * 1e-15 / (p.values[2] * 1e-12)) - 0.5 * gmax;
    int bin = i < (p.n + 1) / 2 ? i : i - p.n;
    double frequency = double(bin) * 1000.0 / (p.n * p.values[0] * p.values[4]);
    double amplitude = exp(0.5 * g * p.values[3] * (1.0 - frequency * frequency));
    if (reinterpret_cast<int64_t const*>(initial)[4])
    {
        // Parseval：逆 FFT 除以 N，按双偏振整窗能量归一化后再叠加噪声。
        double scale=*noise_energy>0 ? sqrt(initial[3]*p.n/(*noise_energy*p.values[0]*1e-15)) : 0.0;
        signal[i].x=float(signal[i].x*amplitude+generated[i].x*scale);
        signal[i].y=float(signal[i].y*amplitude+generated[i].y*scale);
        signal[p.n+i].x=float(signal[p.n+i].x*amplitude+generated[p.n+i].x*scale);
        signal[p.n+i].y=float(signal[p.n+i].y*amplitude+generated[p.n+i].y*scale);
    }
    else
    {
        signal[i].x = float(signal[i].x * amplitude + noise[i]);
        signal[i].y = float(signal[i].y * amplitude + noise[p.n+i]);
        signal[p.n+i].x = float(signal[p.n+i].x * amplitude + noise[2*p.n+i]);
        signal[p.n+i].y = float(signal[p.n+i].y * amplitude + noise[3*p.n+i]);
    }
}

__global__ void finish(cufftComplex const* signal, float* output, Affine const* prefix,
    double const* initial, double* final_state, Parameters p)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    float scale = 1.0f / p.n;
    output[i] = signal[i].x * scale;
    output[p.n+i] = signal[i].y * scale;
    output[2*p.n+i] = signal[p.n+i].x * scale;
    output[3*p.n+i] = signal[p.n+i].y * scale;
    if (i == 0)
    {
        *final_state = prefix[p.n-1].a * *initial + prefix[p.n-1].b;
        auto *source=reinterpret_cast<uint64_t const*>(initial);
        auto *target=reinterpret_cast<uint64_t*>(final_state);
        target[1]=source[1];target[2]=source[2]+1;target[3]=source[3];target[4]=source[4];
    }
}

class EDFPlugin final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime
{
    Parameters m_parameters;
    mutable cufftHandle m_plan = 0;
    mutable size_t m_temporary = 0;
    mutable std::mutex m_mutex;
    PluginField m_fields[2];
    PluginFieldCollection m_collection;
    void prepare() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_plan) return;
        check(cufftCreate(&m_plan));
        check(cufftSetAutoAllocation(m_plan, 0));
        check(cufftMakePlan1d(m_plan, m_parameters.n, CUFFT_C2C, 2, &m_temporary));
        size_t temporary = 0;
        check(cub::DeviceScan::InclusiveScan(nullptr, temporary,
            static_cast<Affine*>(nullptr), static_cast<Affine*>(nullptr), Compose{}, m_parameters.n));
        m_temporary = std::max(m_temporary, temporary);
        check(cub::DeviceReduce::Sum(nullptr, temporary, static_cast<double*>(nullptr), static_cast<double*>(nullptr), m_parameters.n));
        m_temporary = std::max(m_temporary, temporary);
        check(cub::DeviceReduce::Max(nullptr, temporary, static_cast<double*>(nullptr), static_cast<double*>(nullptr), m_parameters.n));
        m_temporary = std::max(m_temporary, temporary);
    }
public:
    explicit EDFPlugin(Parameters parameters) : m_parameters(parameters)
    {
        m_fields[0] = PluginField{"sample_size", &m_parameters.n, PluginFieldType::kINT32, 1};
        m_fields[1] = PluginField{"parameters", m_parameters.values, PluginFieldType::kFLOAT64, 8};
        m_collection = {2, m_fields};
    }
    ~EDFPlugin() override { if (m_plan) cufftDestroy(m_plan); }
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    EDFPlugin* clone() noexcept override { return new EDFPlugin(m_parameters); }
    char const* getPluginName() const noexcept override { return plugin_name; }
    char const* getPluginVersion() const noexcept override { return "2"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t inputs, DynamicPluginTensorDesc const*, int32_t outputs) noexcept override
    { return inputs == 3 && outputs == 2 ? 0 : -1; }
    bool supportsFormatCombination(int32_t position, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override
    {
        // INT64 只承载双精度状态的原始 8 字节，TensorRT 不对它做数值运算。
        DataType type = position == 2 || position == 4 ? DataType::kINT64 : DataType::kFLOAT;
        return io[position].desc.type == type && io[position].desc.format == TensorFormat::kLINEAR;
    }
    int32_t getOutputShapes(DimsExprs const* inputs, int32_t, DimsExprs const*, int32_t,
        DimsExprs* outputs, int32_t, IExprBuilder&) noexcept override
    { outputs[0] = inputs[0]; outputs[1] = inputs[2]; return 0; }
    int32_t getOutputDataTypes(DataType* outputs, int32_t, DataType const*, int32_t) const noexcept override
    { outputs[0] = DataType::kFLOAT; outputs[1] = DataType::kINT64; return 0; }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        try
        {
            prepare();
            return 2*aligned(m_parameters.n*sizeof(Affine)) + 3*aligned(m_parameters.n*sizeof(double))
                + 2*aligned(2*m_parameters.n*sizeof(cufftComplex)) + 768 + aligned(m_temporary);
        }
        catch (std::exception const& error) { std::fprintf(stderr,"[EDF Plugin] %s\n",error.what()); return 0; }
    }
    int32_t onShapeChange(PluginTensorDesc const* inputs, int32_t count, PluginTensorDesc const*, int32_t) noexcept override
    {
        try
        {
            if (count != 3 || inputs[0].dims.nbDims != 2 || inputs[0].dims.d[0] != 4
                || inputs[0].dims.d[1] != m_parameters.n || inputs[1].dims.nbDims != 2
                || inputs[1].dims.d[0] != 4 || inputs[1].dims.d[1] != m_parameters.n
                || inputs[2].dims.nbDims != 1 || inputs[2].dims.d[0] != 5) return -1;
            prepare(); return 0;
        }
        catch (std::exception const& error) { std::fprintf(stderr,"[EDF Plugin] %s\n",error.what()); return -1; }
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &m_collection; }
    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs,
        void* const* outputs, void* workspace, cudaStream_t stream) noexcept override
    {
        try
        {
            char* cursor = static_cast<char*>(workspace);
            auto take = [&](size_t bytes) { char* value=cursor; cursor+=aligned(bytes); return value; };
            int n=m_parameters.n;
            auto* coefficients_buffer=reinterpret_cast<Affine*>(take(n*sizeof(Affine)));
            auto* prefix=reinterpret_cast<Affine*>(take(n*sizeof(Affine)));
            auto* power=reinterpret_cast<double*>(take(n*sizeof(double)));
            auto* gains=reinterpret_cast<double*>(take(n*sizeof(double)));
            auto* signal=reinterpret_cast<cufftComplex*>(take(2*n*sizeof(cufftComplex)));
            auto* generated=reinterpret_cast<cufftComplex*>(take(2*n*sizeof(cufftComplex)));
            auto* noise_power=reinterpret_cast<double*>(take(n*sizeof(double)));
            auto* energy=reinterpret_cast<double*>(take(sizeof(double)));
            auto* maximum=reinterpret_cast<double*>(take(sizeof(double)));
            auto* noise_energy=reinterpret_cast<double*>(take(sizeof(double)));
            void* temporary=cursor;
            auto* initial=static_cast<double const*>(inputs[2]);
            int blocks=(n+255)/256;
            coefficients<<<blocks,256,0,stream>>>(static_cast<float const*>(inputs[0]),power,coefficients_buffer,
                static_cast<int64_t const*>(inputs[2]),generated,noise_power,m_parameters);
            size_t bytes=m_temporary;
            check(cub::DeviceScan::InclusiveScan(temporary,bytes,coefficients_buffer,prefix,Compose{},n,stream));
            apply_time_gain<<<blocks,256,0,stream>>>(static_cast<float const*>(inputs[0]),initial,prefix,power,gains,signal,m_parameters);
            bytes=m_temporary;
            check(cub::DeviceReduce::Sum(temporary,bytes,power,energy,n,stream));
            bytes=m_temporary;
            check(cub::DeviceReduce::Max(temporary,bytes,gains,maximum,n,stream));
            bytes=m_temporary;
            check(cub::DeviceReduce::Sum(temporary,bytes,noise_power,noise_energy,n,stream));
            check(cufftSetStream(m_plan,stream));
            check(cufftSetWorkArea(m_plan,temporary));
            check(cufftExecC2C(m_plan,signal,signal,CUFFT_FORWARD));
            apply_spectral_gain<<<blocks,256,0,stream>>>(signal,static_cast<float const*>(inputs[1]),energy,maximum,initial,generated,noise_energy,m_parameters);
            check(cufftExecC2C(m_plan,signal,signal,CUFFT_INVERSE));
            finish<<<blocks,256,0,stream>>>(signal,static_cast<float*>(outputs[0]),prefix,initial,static_cast<double*>(outputs[1]),m_parameters);
            check(cudaGetLastError()); return 0;
        }
        catch (std::exception const& error) { std::fprintf(stderr,"[EDF Plugin] %s\n",error.what()); return -1; }
    }
};

class EDFCreator final : public IPluginCreatorV3One
{
    PluginField m_fields[2]{{"sample_size",nullptr,PluginFieldType::kINT32,1},
        {"parameters",nullptr,PluginFieldType::kFLOAT64,8}};
    PluginFieldCollection m_collection{2,m_fields};
public:
    char const* getPluginName() const noexcept override { return plugin_name; }
    char const* getPluginVersion() const noexcept override { return "2"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &m_collection; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fields, TensorRTPhase) noexcept override
    {
        Parameters parameters{};
        for (int i=0;i<fields->nbFields;++i)
        {
            auto const& field=fields->fields[i];
            if (std::strcmp(field.name,"sample_size")==0 && field.length==1) std::memcpy(&parameters.n,field.data,sizeof(int));
            if (std::strcmp(field.name,"parameters")==0 && field.length==8) std::memcpy(parameters.values,field.data,8*sizeof(double));
        }
        if (parameters.n<=0 || parameters.values[0]<=0 || parameters.values[2]<=0 || parameters.values[4]<=0 || parameters.values[7]<=0) return nullptr;
        return new EDFPlugin(parameters);
    }
};
}

extern "C" bool initEdfTensorRTPlugin()
{
    static edf_trt::EDFCreator creator;
    static bool registered=getPluginRegistry()->registerCreator(creator,"");
    return registered;
}
