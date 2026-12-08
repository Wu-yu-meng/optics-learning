//优化前的CPU实现，仅用于固定随机种子的数值和耗时对照。
#pragma once
#include "optical_element/OpticalElement.hpp"
#include <cstdint>
#include <random>
//EDF只考虑其增益效果，不考虑其作为光纤的Kerr效应和二阶色散
//采用有限增益带宽的饱和增益模型，保留带限噪声，可按往返时间推进增益恢复

class EDFReference : public OpticalElement
{
public:
    //第四个参数为增益带宽THz；噪声能量单位pJ/次传播，设为0可关闭；独立的噪声带宽单位也为THz。
    //增益恢复时间设为0时使用原饱和增益模型；启用时每次传播对应一个往返时间，单位均为s。
    EDFReference(double g_0, double E_sat, double length, double gain_bandwidth_thz = 10.0,
        double ase_noise_energy_pj_per_pass = 0.0, std::uint64_t random_seed = 20261018, double noise_bandwidth_thz = 10.0,
        double gain_recovery_time_s = 0.0, double round_trip_time_s = 0.0);
    OpticalOutputs propagate(const OpticalInputs& input_optical_fields) override;//传播时会推进随机数生成器状态
    void reset_noise();//恢复初始随机种子，便于重复实验

private:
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
};
