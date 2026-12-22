#include "optical_element/EDF.hpp"
#ifdef EDF_ENABLE_TENSORRT
#include "optical_element/EDFTensorRT.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <exception>

namespace
{
//只划分CPU逐点计算任务，FFT始终使用完整的N点窗口。
constexpr Eigen::Index cpu_chunk_size = 4096;
}

namespace
{
struct NoiseFrame
{
    cv::Mat values;
    Eigen::ArrayXd block_energy;
};

//The original RNG draw order, Gaussian transform, and energy-reduction order are retained.
void generate_noise(NoiseFrame &frame,std::mt19937_64 &engine,const Eigen::ArrayXd &profile)
{
    const Eigen::Index count = profile.size();
    frame.values.create(2,static_cast<int>(count),CV_64FC2);
    const int blocks = static_cast<int>((count + cpu_chunk_size - 1) / cpu_chunk_size);
    frame.block_energy.resize(blocks);
    auto *x = frame.values.ptr<cv::Vec2d>(0);
    auto *y = frame.values.ptr<cv::Vec2d>(1);
    for (Eigen::Index i = 0; i < count; ++i)
    {
        for (int row = 0; row < 2; ++row)
        {
            double a,b,r;
            do
            {
                a = 2.0 * std::generate_canonical<double,std::numeric_limits<double>::digits>(engine) - 1.0;
                b = 2.0 * std::generate_canonical<double,std::numeric_limits<double>::digits>(engine) - 1.0;
                r = a*a+b*b;
            } while (r > 1.0 || r == 0.0);
            (row == 0 ? x : y)[i] = cv::Vec2d(b,a);
        }
    }
    cv::parallel_for_(cv::Range(0,blocks),[&](const cv::Range &range)
    {
        for (int block = range.start; block < range.end; ++block)
        {
            double energy = 0.0;
            const Eigen::Index end = std::min(count,static_cast<Eigen::Index>(block+1)*cpu_chunk_size);
            for (Eigen::Index i = static_cast<Eigen::Index>(block)*cpu_chunk_size; i < end; ++i)
            {
                for (int row = 0; row < 2; ++row)
                {
                    cv::Vec2d &v = (row == 0 ? x : y)[i];
                    const double radius = v[1]*v[1]+v[0]*v[0];
                    const double multiplier = std::sqrt(-2.0*std::log(radius)/radius);
                    v[0] = profile(i)*(v[0]*multiplier);
                    v[1] = profile(i)*(v[1]*multiplier);
                    energy += v[0]*v[0]+v[1]*v[1];
                }
            }
            frame.block_energy(block) = energy;
        }
    });
}
}

struct EDF::NoiseGenerator
{
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::unique_ptr<NoiseFrame>> free,ready;
    bool stopped = false;
    std::exception_ptr error;
    std::thread worker;
    NoiseGenerator(const Eigen::ArrayXd &amplitude,std::uint64_t seed)
    {
        free.push_back(std::make_unique<NoiseFrame>());
        free.push_back(std::make_unique<NoiseFrame>());
        worker = std::thread([this,profile=Eigen::ArrayXd(amplitude),seed]
        {
            std::mt19937_64 engine(seed);
            try
            {
                while (true)
                {
                    std::unique_ptr<NoiseFrame> frame;
                    {
                        std::unique_lock lock(mutex);
                        changed.wait(lock,[this]{return stopped || !free.empty();});
                        if (stopped) return;
                        frame = std::move(free.front());free.pop_front();
                    }
                    generate_noise(*frame,engine,profile);
                    {
                        std::lock_guard lock(mutex);
                        if (stopped) return;
                        ready.push_back(std::move(frame));
                    }
                    changed.notify_all();
                }
            }
            catch (...)
            {
                std::lock_guard lock(mutex);error=std::current_exception();changed.notify_all();
            }
        });
    }
    ~NoiseGenerator()
    {
        {std::lock_guard lock(mutex);stopped=true;}
        changed.notify_all();
        worker.join();
    }
    std::unique_ptr<NoiseFrame> take()
    {
        std::unique_lock lock(mutex);
        changed.wait(lock,[this]{return error || !ready.empty();});
        if (error) std::rethrow_exception(error);
        auto frame=std::move(ready.front());ready.pop_front();return frame;
    }
    void recycle(std::unique_ptr<NoiseFrame> frame)
    {
        {std::lock_guard lock(mutex);free.push_back(std::move(frame));}
        changed.notify_all();
    }
};

EDF::~EDF() = default;

EDF::EDF(double g_0, double E_sat, double length, double gain_bandwidth_thz,
         double ase_noise_energy_pj_per_pass, std::uint64_t random_seed, double noise_bandwidth_thz,
         double gain_recovery_time_s, double time_dependent_gain_per_m,
         bool profiling_enabled, double report_interval_ms, const std::string &name, bool noise_prefetch,
         const std::string &tensorrt_model_path, bool cuda_graph, bool gpu_noise)
    : m_noise_prefetch(noise_prefetch),
      m_active_noise_seed(random_seed),
      m_g_0(g_0),
      m_E_sat(E_sat),
      m_length(length),
      m_gain_recovery_time_s(gain_recovery_time_s),
      m_time_dependent_gain_0_per_m(time_dependent_gain_per_m),
      m_time_dependent_gain_per_m(time_dependent_gain_per_m),
      m_gain_bandwidth_thz(gain_bandwidth_thz),
      m_noise_bandwidth_thz(noise_bandwidth_thz),
      m_ase_noise_energy_pj_per_pass(ase_noise_energy_pj_per_pass),
      m_random_seed(random_seed),
      m_random_engine(random_seed),
      m_timings("EDF." + name,profiling_enabled,report_interval_ms)
{
    if (!std::isfinite(m_gain_recovery_time_s) || m_gain_recovery_time_s < 0.0)
    {
        throw std::invalid_argument("[EDF]增益恢复时间必须为非负有限数，单位s");
    }
    if (!std::isfinite(m_time_dependent_gain_0_per_m) || m_time_dependent_gain_0_per_m < 0.0)
    {
        throw std::invalid_argument("[EDF]时间相关小信号增益必须为非负有限数，单位m^-1");
    }
    if (!tensorrt_model_path.empty())
    {
#ifdef EDF_ENABLE_TENSORRT
        m_tensorrt=std::make_unique<EDFTensorRT>(tensorrt_model_path,
            std::array<double,7>{{g_0,E_sat,length,gain_bandwidth_thz,gain_recovery_time_s,time_dependent_gain_per_m,noise_bandwidth_thz}},
            profiling_enabled,report_interval_ms,cuda_graph,gpu_noise);
#else
        throw std::runtime_error("[EDF]当前构建未启用 EDF TensorRT 后端");
#endif
    }
}

void EDF::prepare_buffers(Eigen::Index sample_size, double sample_stride_fs)
{
    if (m_sample_size == sample_size && m_sample_stride_fs == sample_stride_fs)
    {
        return;
    }
    m_sample_size = sample_size;
    m_sample_stride_fs = sample_stride_fs;
    m_signal_buffer.create(2,static_cast<int>(sample_size),CV_64FC2);
    m_gain_profile.resize(sample_size);
    if (m_ase_noise_energy_pj_per_pass > 0.0)
    {
        m_noise_amplitude_profile.resize(sample_size);
    }

    //固定的增益轮廓和噪声轮廓只计算一次；参数和采样窗口保持不变。
    const double frequency_stride_thz = 1000.0 / (static_cast<double>(sample_size) * sample_stride_fs);
    for (Eigen::Index column = 0; column < sample_size; ++column)
    {
        //物理频偏与标准DFT坐标反号；增益谱和噪声谱均关于载频对称。
        const Eigen::Index frequency_index = column < (sample_size + 1) / 2 ? column : column - sample_size;
        const double frequency_offset_thz = -static_cast<double>(frequency_index) * frequency_stride_thz;
        const double normalized_frequency = frequency_offset_thz / m_gain_bandwidth_thz;
        //论文式(1A)：增益滤波为1-(Ω/Ωg)^2；带外为衰减，不截成0。
        m_gain_profile(column) = 1.0 - normalized_frequency * normalized_frequency;
        if (m_ase_noise_energy_pj_per_pass > 0.0)
        {
            const double normalized_noise_frequency = frequency_offset_thz / m_noise_bandwidth_thz;
            const double noise_power_profile = std::exp(-4.0 * std::log(2.0) * normalized_noise_frequency * normalized_noise_frequency);
            m_noise_amplitude_profile(column) = std::sqrt(noise_power_profile);
        }
    }
    bool cpu_noise=true;
#ifdef EDF_ENABLE_TENSORRT
    cpu_noise=!m_tensorrt || !m_tensorrt->gpu_noise();
#endif
    if (cpu_noise && m_noise_prefetch && m_ase_noise_energy_pj_per_pass > 0.0)
        m_noise_generator = std::make_unique<NoiseGenerator>(m_noise_amplitude_profile,m_active_noise_seed);

}

OpticalOutputs EDF::propagate(const OpticalInputs &input_optical_fields)
{
    const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
    const OpticalField& input_optical_field = input_optical_fields.at("in").get();
    const OpticalField::Polarization &polarization = input_optical_field.polarization();//偏振
    const Eigen::Index sample_size = polarization.cols();
    prepare_buffers(sample_size,input_optical_field.basic_info().sample_stride);
    const TimingRecorder::Clock::time_point prepared = TimingRecorder::Clock::now();
#ifdef EDF_ENABLE_TENSORRT
    if (m_tensorrt)
    {
        // 默认由计算图生成 GPU 噪声；关闭 gpu_noise 时保留原 CPU 随机序列。
        std::unique_ptr<NoiseFrame> owned;
        NoiseFrame synchronous;
        NoiseFrame *noise=nullptr;
        double scale=0.0;
        if (!m_tensorrt->gpu_noise() && m_ase_noise_energy_pj_per_pass>0.0)
        {
            if (m_noise_generator) owned=m_noise_generator->take();
            else generate_noise(synchronous,m_random_engine,m_noise_amplitude_profile);
            noise=owned ? owned.get() : &synchronous;
            double energy=0.0;
            for (Eigen::Index i=0;i<noise->block_energy.size();++i) energy+=noise->block_energy(i);
            double raw=energy*input_optical_field.basic_info().sample_stride*1e-15/static_cast<double>(sample_size);
            if (raw>0) scale=std::sqrt(m_ase_noise_energy_pj_per_pass*1e-12/raw);
        }
        const auto noise_ready=TimingRecorder::Clock::now();
        auto result=m_tensorrt->propagate(input_optical_field,noise ? &noise->values : nullptr,scale,m_time_dependent_gain_per_m,
            m_active_noise_seed,m_noise_iteration,m_ase_noise_energy_pj_per_pass);
        if (owned) m_noise_generator->recycle(std::move(owned));
        m_timings.add("noise_wait_or_generate",prepared,noise_ready);
        m_timings.add("total",started,TimingRecorder::Clock::now());
        m_timings.finish_sample();
        return result;
    }
#endif
    cv::Vec2d *signal_x = m_signal_buffer.ptr<cv::Vec2d>(0);
    cv::Vec2d *signal_y = m_signal_buffer.ptr<cv::Vec2d>(1);
    
    //计算光场的能量
    double energy_j = 0;//光场能量J
    double sample_stride_s = input_optical_field.basic_info().sample_stride * 1.0e-15;//采样步长s
    const double saturation_energy_j = m_E_sat * 1.0e-12;
    const bool dynamic_gain_enabled = m_gain_recovery_time_s > 0.0 && m_time_dependent_gain_0_per_m > 0.0;
    double maximum_time_dependent_gain_per_m = dynamic_gain_enabled ? m_time_dependent_gain_per_m : 0.0;
    for (Eigen::Index i = 0; i < sample_size; i++)
    {
        //计算能量时一起打包输入，之后直接在OpenCV缓冲区中进行频谱计算。
        signal_x[i] = cv::Vec2d(polarization(0,i).real(),polarization(0,i).imag());
        signal_y[i] = cv::Vec2d(polarization(1,i).real(),polarization(1,i).imag());
        //瞬时功率w P(t)=|Ax(t)|²+|Ay(t)|²
        double power_w = std::norm(polarization(0,i)) + std::norm(polarization(1,i));
        
        //求和(离散积分)得到能量
        energy_j += power_w * sample_stride_s;

        if (dynamic_gain_enabled)
        {
            //论文式(4A)：dgTD/dt=(gTD0-gTD)/Tg-gTD*P/Eg。
            //本采样间隔内P保持不变，解析求末态和间隔平均值，避免强脉冲下Euler产生负增益。
            const double rate_per_s = 1.0 / m_gain_recovery_time_s + power_w / saturation_energy_j;
            const double response = rate_per_s * sample_stride_s;
            const double change_fraction = -std::expm1(-response);
            const double equilibrium_gain_per_m = m_time_dependent_gain_0_per_m / (m_gain_recovery_time_s * rate_per_s);
            const double average_gain_per_m = equilibrium_gain_per_m
                + (m_time_dependent_gain_per_m - equilibrium_gain_per_m) * change_fraction / response;
            m_time_dependent_gain_per_m += (equilibrium_gain_per_m - m_time_dependent_gain_per_m) * change_fraction;
            maximum_time_dependent_gain_per_m = std::max(maximum_time_dependent_gain_per_m,m_time_dependent_gain_per_m);

            //沿时间先施加GDR，再对整个窗口施加频域增益；两个偏振共享由总功率决定的增益。
            const double amplitude_gain = std::exp(0.5 * average_gain_per_m * m_length);
            signal_x[i] *= amplitude_gain;
            signal_y[i] *= amplitude_gain;
        }
    }
    const TimingRecorder::Clock::time_point packed = TimingRecorder::Clock::now();

    //论文式(2A)：与时间无关的增益由整个窗口能量决定，不再叠加原来的逐圈慢增益方程。
    const double saturated_gain_per_m = m_g_0 * std::exp(-energy_j / saturation_energy_j);
    //论文的基线修正g'=g-gm/2，gm为本窗口gTD的最大值；关闭GDR时修正也为0。
    const double g = saturated_gain_per_m - 0.5 * maximum_time_dependent_gain_per_m;
    const TimingRecorder::Clock::time_point gain_updated = TimingRecorder::Clock::now();

    //转到频域，按论文的抛物线轮廓施加有限带宽增益。
    cv::dft(m_signal_buffer,m_signal_buffer,cv::DFT_ROWS);
    const TimingRecorder::Clock::time_point transformed = TimingRecorder::Clock::now();
    const int block_count = static_cast<int>((sample_size + cpu_chunk_size - 1) / cpu_chunk_size);
    cv::parallel_for_(cv::Range(0,block_count),[&](const cv::Range &range)
    {
        const Eigen::Index end = std::min(sample_size,static_cast<Eigen::Index>(range.end) * cpu_chunk_size);
        for (Eigen::Index column = static_cast<Eigen::Index>(range.start) * cpu_chunk_size; column < end; ++column)
        {
            //功率增益系数单位m^-1；场振幅乘exp[g(f)*L/2]。
            const double amplitude_gain = std::exp(0.5 * g * m_length * m_gain_profile(column));
            signal_x[column] *= amplitude_gain;
            signal_y[column] *= amplitude_gain;
        }
    });
    const TimingRecorder::Clock::time_point amplified = TimingRecorder::Clock::now();

    //添加噪声
    if (m_ase_noise_energy_pj_per_pass > 0.0)
    {
        std::unique_ptr<NoiseFrame> owned;
        NoiseFrame synchronous;
        if (m_noise_generator) owned = m_noise_generator->take();
        else generate_noise(synchronous,m_random_engine,m_noise_amplitude_profile);
        NoiseFrame &noise = owned ? *owned : synchronous;
        const cv::Vec2d *noise_x = noise.values.ptr<cv::Vec2d>(0);
        const cv::Vec2d *noise_y = noise.values.ptr<cv::Vec2d>(1);
        const auto noise_ready = TimingRecorder::Clock::now();
        //Parseval：当前逆DFT除以N，时域噪声总能量为dt/N乘频域模平方和。
        //按固定块顺序汇总，结果不依赖工作线程的调度顺序。
        double spectrum_energy = 0.0;
        for (int block = 0; block < block_count; ++block)
        {
            spectrum_energy += noise.block_energy(block);
        }
        const double raw_noise_energy_j = spectrum_energy * sample_stride_s / static_cast<double>(sample_size);
        const TimingRecorder::Clock::time_point noise_prepared = TimingRecorder::Clock::now();
        if (raw_noise_energy_j > 0.0)
        {
            //按整个窗口、两个偏振的总能量归一化，避免噪声能量随采样点数或步长改变。
            const double target_noise_energy_j = m_ase_noise_energy_pj_per_pass * 1.0e-12;
            const double noise_scale = std::sqrt(target_noise_energy_j / raw_noise_energy_j);
            //噪声加在复包络上，参与后续相干传播；本次噪声不再经过上面的增益放大。
            //在频域加到已放大的信号上，利用线性性将两次逆变换合并为一次。
            cv::parallel_for_(cv::Range(0,block_count),[&](const cv::Range &range)
            {
                const Eigen::Index end = std::min(sample_size,static_cast<Eigen::Index>(range.end) * cpu_chunk_size);
                for (Eigen::Index column = static_cast<Eigen::Index>(range.start) * cpu_chunk_size; column < end; ++column)
                {
                    signal_x[column] += noise_x[column] * noise_scale;
                    signal_y[column] += noise_y[column] * noise_scale;
                }
            });
        }
        if (owned) m_noise_generator->recycle(std::move(owned));
        m_timings.add("noise_wait_or_generate",amplified,noise_ready);
        m_timings.add("noise_normalize_and_add",noise_prepared,TimingRecorder::Clock::now());
    }

    const TimingRecorder::Clock::time_point noise_added = TimingRecorder::Clock::now();
    cv::dft(m_signal_buffer,m_signal_buffer,cv::DFT_ROWS | cv::DFT_INVERSE | cv::DFT_SCALE);
    const TimingRecorder::Clock::time_point inverted = TimingRecorder::Clock::now();
    OpticalField::Polarization output_polarization(2,sample_size);
    for (Eigen::Index column = 0; column < sample_size; ++column)
    {
        output_polarization(0,column) = std::complex<double>(signal_x[column][0],signal_x[column][1]);
        output_polarization(1,column) = std::complex<double>(signal_y[column][0],signal_y[column][1]);
    }

    //返回
    OpticalOutputs output_fields;
    output_fields.emplace("out",OpticalField(std::move(output_polarization),input_optical_field.basic_info()));
    const TimingRecorder::Clock::time_point finished = TimingRecorder::Clock::now();
    m_timings.add("cache_prepare",started,prepared);
    m_timings.add("pack_input_energy_and_gdr",prepared,packed);
    m_timings.add("gain_update",packed,gain_updated);
    m_timings.add("fft_forward",gain_updated,transformed);
    m_timings.add("gain_spectrum",transformed,amplified);
    m_timings.add("fft_inverse",noise_added,inverted);
    m_timings.add("unpack",inverted,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample();
    return output_fields;

}

void EDF::reset_noise()
{
    const double gain = m_time_dependent_gain_per_m;
    reset(m_random_seed);
    m_time_dependent_gain_per_m = gain;
}

void EDF::reset(std::uint64_t random_seed)
{
    m_time_dependent_gain_per_m = m_time_dependent_gain_0_per_m;
    m_noise_generator.reset();
    m_active_noise_seed = random_seed;
    m_noise_iteration=0;
    m_random_engine.seed(random_seed);
    bool cpu_noise=true;
#ifdef EDF_ENABLE_TENSORRT
    cpu_noise=!m_tensorrt || !m_tensorrt->gpu_noise();
#endif
    if (cpu_noise && m_noise_prefetch && m_sample_size > 0 && m_ase_noise_energy_pj_per_pass > 0.0)
        m_noise_generator = std::make_unique<NoiseGenerator>(m_noise_amplitude_profile,random_seed);
}
