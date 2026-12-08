#pragma once
#include "OpticalElement.hpp"
#include "profiling/TimingRecorder.hpp"
#include <opencv2/core.hpp>
#include <cstdint>
#include <random>
//EDF只考虑其增益效果，不考虑其作为光纤的Kerr效应和二阶色散
//采用有限增益带宽的饱和增益模型，保留带限噪声，可按往返时间推进增益恢复

class EDF : public OpticalElement
{
public:
    //第四个参数为增益带宽THz；噪声能量单位pJ/次传播，设为0可关闭；独立的噪声带宽单位也为THz。
    //增益恢复时间设为0时使用原饱和增益模型；启用时每次传播对应一个往返时间，单位均为s。
    EDF(double g_0, double E_sat, double length, double gain_bandwidth_thz = 10.0,
        double ase_noise_energy_pj_per_pass = 0.0, std::uint64_t random_seed = 20261018, double noise_bandwidth_thz = 10.0,
        double gain_recovery_time_s = 0.0, double round_trip_time_s = 0.0,
        bool profiling_enabled = false, double report_interval_ms = 2000.0, const std::string &name = "edf");
    OpticalOutputs propagate(const OpticalInputs& input_optical_fields) override;//传播时会推进随机数生成器状态
    void reset_noise();//恢复初始随机种子，便于重复实验

private:
    void prepare_buffers(Eigen::Index sample_size, double sample_stride_fs);//网格变化时更新缓冲区和固定频谱
    double m_g_0;//小信号增益m^-1
    double m_E_sat;//饱和脉冲能量pJ
    double m_length;//长度m
    double m_gain_recovery_time_s;//无信号时的增益恢复时间s，0表示关闭动态增益
    double m_round_trip_time_s;//光场往返一圈的时间s，不是采样步长或UI刷新间隔
    double m_gain_per_m;//当前增益m^-1，跨圈保存，初始为小信号增益
    double m_gain_bandwidth_thz;//增益系数谱的高斯半高全宽THz
    double m_noise_bandwidth_thz;//噪声功率谱的高斯半高全宽THz，不影响信号增益
    double m_ase_noise_energy_pj_per_pass;//每次传播加入的双偏振噪声总能量pJ
    std::uint64_t m_random_seed;//初始随机种子
    std::mt19937_64 m_random_engine;//持续生成噪声，每次传播使用新的随机样本
    Eigen::Index m_sample_size = 0;
    double m_sample_stride_fs = 0.0;
    cv::Mat m_signal_buffer;//两行连续复数，直接用于CPU FFT和频谱运算
    cv::Mat m_noise_buffer;//复用噪声频谱，同时暂存高斯变换前的随机数对
    Eigen::ArrayXd m_gain_profile;
    Eigen::ArrayXd m_noise_amplitude_profile;
    Eigen::ArrayXd m_noise_block_energy;
    TimingRecorder m_timings;
};
