#include "instrument/Photodetector.hpp"
#include "instrument/EmpiricalPhotodetector.hpp"
#include <cmath>
#include <stdexcept>

Photodetector::Photodetector() : Photodetector(Parameters{})
{
}

Photodetector::Photodetector(Parameters parameters)
    : m_parameters(parameters)
{
    if (m_parameters.backend == "empirical")
    {
        m_empirical = std::make_unique<EmpiricalPhotodetector>(m_parameters);
    }
    else if (m_parameters.backend != "rc")
    {
        throw std::invalid_argument("[Photodetector]未知计算方式：" + m_parameters.backend);
    }
}

Photodetector::~Photodetector() = default;

Photodetector::Measurement Photodetector::measure(const OpticalField &optical_field) const
{
    return measure(optical_field,m_observation_id);
}

Photodetector::Measurement Photodetector::measure(const OpticalField &optical_field,size_t observation_id) const
{
    m_observation_id = observation_id;
    if (m_empirical)
    {
        return m_empirical->measure(optical_field,observation_id);
    }
    const OpticalField::BasicInfo &info = optical_field.basic_info();
    const OpticalField::Polarization &polarization = optical_field.polarization();
    const Eigen::Index sample_size = polarization.cols();
    Measurement measurement;
    measurement.sample_stride_s = info.sample_stride * 1.0e-15;
    measurement.start_time_s = info.start_time * 1.0e-15;
    measurement.voltage_v.resize(sample_size);

    //光功率转为光电流，再由负载转为电压。正交偏振的功率直接相加。
    const double conversion_v_per_w = m_parameters.responsivity_a_per_w * m_parameters.load_resistance_ohm;
    const double tau_s = response_time_s();
    const double step = measurement.sample_stride_s / tau_s;
    const double weight = -std::expm1(-step);
    double voltage_v = 0.0;
    for (Eigen::Index column = 0; column < sample_size; ++column)
    {
        const double power_w = std::norm(polarization(0,column)) + std::norm(polarization(1,column));
        const double target_v = conversion_v_per_w * power_w;
        measurement.voltage_v(column) = target_v;
        voltage_v += weight * (target_v - voltage_v);
    }

    //当前光场按N*dt周期延拓，解析求RC的周期稳态初值；不同圈的快时间记录不当作连续采样块。
    voltage_v /= -std::expm1(-step * static_cast<double>(sample_size));
    for (Eigen::Index column = 0; column < sample_size; ++column)
    {
        const double target_v = measurement.voltage_v(column);
        measurement.voltage_v(column) = voltage_v;//t_n时刻的电压。
        //每个采样值代表[t_n,t_n+dt)内恒定的输入，采用RC方程的解析更新。
        voltage_v += weight * (target_v - voltage_v);
    }
    return measurement;
}

const Photodetector::Parameters &Photodetector::parameters() const
{
    return m_parameters;
}

void Photodetector::reset_noise(unsigned int random_seed)
{
    m_parameters.noise_seed = random_seed;
    m_observation_id = 0;
    if (m_empirical)
    {
        m_empirical->reset_noise(random_seed);
    }
}

double Photodetector::response_time_s() const
{
    return m_parameters.load_resistance_ohm * m_parameters.junction_capacitance_f * m_parameters.response_time_scale;
}
