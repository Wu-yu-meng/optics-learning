#pragma once
#include "communication/OpticalField.hpp"
#include <Eigen/Core>
#include <memory>
#include <string>

class EmpiricalPhotodetector;

//光电观测模型；RC参数依据DET01CFC/M手册，empirical使用实测标定。
class Photodetector
{
public:
    struct Parameters
    {
        double responsivity_a_per_w = 0.95;//1550nm处的典型响应度。
        double load_resistance_ohm = 50.0;//输出端的匹配负载。
        double junction_capacitance_f = 2.4e-12;//12V反偏时的结电容。
        double response_time_scale = 1.0;//响应时间的倍率，取正数，小于1时响应更快。
        std::string backend = "rc";//rc或empirical。
        std::string empirical_model_path;//经验标定model.json路径。
        double empirical_fwhm_fs = 1000.0;//经验模板在仿真中的参考脉宽，属于时间尺度映射。
        double energy_reference_pj = 100.0;//固定的输入能量归一化基准，不随每帧峰值改变。
        int noise_bank = 1;//选择第几个标定噪声库，从1开始。
        double noise_multiplier = 1.0;//标定噪声强度的倍率，0关闭噪声。
        unsigned int noise_seed = 20261215;
        size_t noise_block_samples = 4096;//连续抽样的块长。
        bool quantize = true;//经验模式采用标定的无量纲电压级差。
    };

    struct Measurement
    {
        Eigen::RowVectorXd voltage_v;//保留原接口名；RC为V，经验模式为无量纲信号。
        double sample_stride_s;
        double start_time_s;
        bool normalized = false;//经验模式不宣称已标定绝对光电转换增益。
    };

    Photodetector();
    explicit Photodetector(Parameters parameters);
    ~Photodetector();
    Measurement measure(const OpticalField &optical_field) const;
    Measurement measure(const OpticalField &optical_field,size_t observation_id) const;//不同圈更新噪声，同一圈重绘复用。
    void reset_noise(unsigned int random_seed);//回合开始时重设观测噪声
    const Parameters &parameters() const;
    double response_time_s() const;//RC模式的时间常数，单位s。

private:
    Parameters m_parameters;
    std::unique_ptr<EmpiricalPhotodetector> m_empirical;
    mutable size_t m_observation_id = 0;
};
