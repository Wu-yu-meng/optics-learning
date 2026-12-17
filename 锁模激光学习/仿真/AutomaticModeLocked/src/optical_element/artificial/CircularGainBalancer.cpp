#include "optical_element/artificial/CircularGainBalancer.hpp"
#include <cmath>
#include <complex>
#include <numbers>
#include <utility>

CircularGainBalancer::CircularGainBalancer(double strength,bool enabled)
    : m_strength(strength),
      m_enabled(enabled)
{
}

OpticalOutputs CircularGainBalancer::propagate(const OpticalInputs &input_optical_fields)
{
    const OpticalField &input_optical_field = input_optical_fields.at("in").get();
    OpticalOutputs output_fields;
    if (!m_enabled || m_strength == 0.0)
    {
        output_fields.emplace("out",input_optical_field);
        return output_fields;
    }

    const OpticalField::Polarization &polarization = input_optical_field.polarization();
    const Eigen::Index sample_size = polarization.cols();
    if (m_unit_circle.size() != sample_size)
    {
        m_unit_circle.resize(sample_size);
        for (Eigen::Index column = 0; column < sample_size; ++column)
        {
            const double angle_rad = 2.0 * std::numbers::pi_v<double> * static_cast<double>(column) / static_cast<double>(sample_size);
            m_unit_circle(column) = std::polar(1.0,angle_rad);
        }
    }

    //采样间隔相同，计算归一化重心时dt约去；两个偏振的功率作为共同权重。
    double input_power_sum = 0.0;
    std::complex<double> weighted_position{0.0,0.0};
    for (Eigen::Index column = 0; column < sample_size; ++column)
    {
        const double power_w = std::norm(polarization(0,column)) + std::norm(polarization(1,column));
        input_power_sum += power_w;
        weighted_position += power_w * m_unit_circle(column);
    }
    //全零光场保持为零，不产生额外的光。
    if (input_power_sum == 0.0)
    {
        output_fields.emplace("out",input_optical_field);
        return output_fields;
    }
    const std::complex<double> center_of_mass = weighted_position / input_power_sum;

    //h=-strength*Re(Z*exp(-i*theta))；场振幅乘exp(h/2)，局部相位和偏振方向保持不变。
    OpticalField::Polarization output_polarization(2,sample_size);
    double output_power_sum = 0.0;
    for (Eigen::Index column = 0; column < sample_size; ++column)
    {
        const double projection = std::real(center_of_mass * std::conj(m_unit_circle(column)));
        const double amplitude_gain = std::exp(-0.5 * m_strength * projection);
        output_polarization.col(column) = polarization.col(column) * amplitude_gain;
        output_power_sum += std::norm(output_polarization(0,column)) + std::norm(output_polarization(1,column));
    }

    //恢复输入总能量，只调整时间分布，不改变采样窗口和步长。
    output_polarization *= std::sqrt(input_power_sum / output_power_sum);
    output_fields.emplace("out",OpticalField(std::move(output_polarization),input_optical_field.basic_info()));
    return output_fields;
}
