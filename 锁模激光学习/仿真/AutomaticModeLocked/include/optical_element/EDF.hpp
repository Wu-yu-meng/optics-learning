#pragma once
#include "OpticalElement.hpp"
#include "profiling/TimingRecorder.hpp"
#include <opencv2/core.hpp>
#include <cstdint>
#include <random>
#include <memory>
#ifdef EDF_ENABLE_TENSORRT
class EDFTensorRT;
#endif
//EDF只考虑其增益效果，不考虑其作为光纤的Kerr效应和二阶色散
//采用GDR论文的指数饱和增益、抛物线增益带宽和逐点耗尽恢复，保留带限噪声

class EDF : public OpticalElement
{
public:
    //第四个参数为论文滤波尺度Ωg/(2π)，单位THz；噪声能量单位pJ/次传播，设为0可关闭。
    //恢复时间或时间相关小信号增益设为0时关闭GDR；一圈时间为输入窗口N*采样步长。
    EDF(double g_0, double E_sat, double length, double gain_bandwidth_thz = 10.0,
        double ase_noise_energy_pj_per_pass = 0.0, std::uint64_t random_seed = 20261018, double noise_bandwidth_thz = 10.0,
        double gain_recovery_time_s = 0.0, double time_dependent_gain_per_m = 0.0,
        bool profiling_enabled = false, double report_interval_ms = 2000.0, const std::string &name = "edf", bool noise_prefetch = true,
        const std::string &tensorrt_model_path = "", bool cuda_graph = true, bool gpu_noise = true);
    ~EDF() override;
    OpticalOutputs propagate(const OpticalInputs& input_optical_fields) override;//传播时会推进随机数生成器状态
    void reset_noise();//恢复初始随机种子，便于重复实验
    void reset(std::uint64_t random_seed);//恢复初始增益并重设噪声，不重建FFT缓冲区
    double gain_state_per_m() const { return m_time_dependent_gain_per_m; }//诊断当前跨圈保存的动态增益

private:
#ifdef EDF_ENABLE_TENSORRT
    std::unique_ptr<EDFTensorRT> m_tensorrt;
#endif
    struct NoiseGenerator;
    std::unique_ptr<NoiseGenerator> m_noise_generator;
    bool m_noise_prefetch;
    std::uint64_t m_active_noise_seed;
    std::uint64_t m_noise_iteration=0;//GPU Philox 每次传播使用下一组样本，reset 时归零
    void prepare_buffers(Eigen::Index sample_size, double sample_stride_fs);//网格变化时更新缓冲区和固定频谱
    double m_g_0;//小信号增益m^-1
    double m_E_sat;//饱和脉冲能量pJ
    double m_length;//长度m
    double m_gain_recovery_time_s;//时间相关增益的恢复时间s，0表示关闭GDR
    double m_time_dependent_gain_0_per_m;//论文gTD0，时间相关小信号增益m^-1
    double m_time_dependent_gain_per_m;//当前gTD，按采样时序更新，窗口末态接到下一圈开头
    double m_gain_bandwidth_thz;//论文滤波尺度Ωg/(2π)，增益系数谱半高全宽为sqrt(2)倍此值
    double m_noise_bandwidth_thz;//噪声功率谱的高斯半高全宽THz，不影响信号增益
    double m_ase_noise_energy_pj_per_pass;//每次传播加入的双偏振噪声总能量pJ
    std::uint64_t m_random_seed;//初始随机种子
    std::mt19937_64 m_random_engine;//持续生成噪声，每次传播使用新的随机样本
    Eigen::Index m_sample_size = 0;
    double m_sample_stride_fs = 0.0;
    cv::Mat m_signal_buffer;//两行连续复数，直接用于CPU FFT和频谱运算
    Eigen::ArrayXd m_gain_profile;
    Eigen::ArrayXd m_noise_amplitude_profile;
    TimingRecorder m_timings;
};
