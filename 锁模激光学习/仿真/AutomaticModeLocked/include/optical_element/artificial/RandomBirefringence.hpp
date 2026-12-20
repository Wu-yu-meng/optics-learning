#pragma once
#include "optical_element/OpticalElement.hpp"
#include <cstdint>
#include <random>

//人工器件：使用随机线性双折射矩阵模拟固定的偏振扰动
class RandomBirefringence : public OpticalElement
{
public:
    RandomBirefringence(double orientation_min_deg,double orientation_max_deg,
                        double delta_phase_min_deg,double delta_phase_max_deg,
                        std::uint64_t random_seed,bool enabled);
    OpticalOutputs propagate(const OpticalInputs &input_optical_fields) override;

    void randomize();//生成下一组扰动，传播过程中保持不变
    void randomize(std::uint64_t random_seed);//重设随机种子并生成扰动，便于复现实验
    void reset();//恢复单位矩阵，不施加扰动
    double orientation_deg() const;//本次扰动的主轴角度
    double delta_phase_deg() const;//本次扰动的相位差fi(y)-fi(x)
    const Eigen::Matrix2cd &jones_matrix() const;//本次扰动的琼斯矩阵

private:
    double m_orientation_min_deg;//主轴角度随机范围，单位deg
    double m_orientation_max_deg;
    double m_delta_phase_min_deg;//相位差随机范围，单位deg
    double m_delta_phase_max_deg;
    bool m_enabled;//是否启用扰动
    std::mt19937_64 m_random_engine;//独立的随机序列，不影响光场和EDF噪声
    double m_orientation_deg;//当前主轴角度
    double m_delta_phase_deg;//当前相位差
    Eigen::Matrix2cd m_jones_matrix;//初始为单位矩阵，所有时间采样点共用，主动随机化时才更新
};
