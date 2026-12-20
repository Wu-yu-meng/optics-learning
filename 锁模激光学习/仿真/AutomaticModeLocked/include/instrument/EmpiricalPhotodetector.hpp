#pragma once
#include "instrument/Photodetector.hpp"
#include <cstdint>
#include <limits>
#include <vector>

//标定模板和连续噪声驱动的无量纲观测，不替换光场传播。
class EmpiricalPhotodetector
{
public:
    explicit EmpiricalPhotodetector(const Photodetector::Parameters &parameters);
    Photodetector::Measurement measure(const OpticalField &optical_field,size_t observation_id) const;
    void reset_noise(unsigned int random_seed);//重设观测噪声并清理上一回合的缓存

private:
    void prepare_noise(Eigen::Index sample_size,size_t observation_id) const;

    Photodetector::Parameters m_parameters;
    Eigen::RowVectorXd m_kernel;//标定网格上的单位系数和响应核。
    double m_coordinate_step;
    double m_power_reference_w;//根据固定能量基准和未缩放响应面积换算，保持直流增益不随倍率改变。
    double m_quantization_step;
    double m_noise_gain;
    std::vector<std::vector<float>> m_noise_bank;
    mutable Eigen::RowVectorXd m_noise;
    mutable size_t m_noise_observation_id = std::numeric_limits<size_t>::max();
};
