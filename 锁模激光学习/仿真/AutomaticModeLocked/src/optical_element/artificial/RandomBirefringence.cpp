#include "optical_element/artificial/RandomBirefringence.hpp"
#include <cmath>
#include <complex>
#include <numbers>
#include <utility>

RandomBirefringence::RandomBirefringence(double orientation_min_deg,double orientation_max_deg,
                                       double delta_phase_min_deg,double delta_phase_max_deg,
                                       std::uint64_t random_seed,bool enabled)
    : m_orientation_min_deg(orientation_min_deg),
      m_orientation_max_deg(orientation_max_deg),
      m_delta_phase_min_deg(delta_phase_min_deg),
      m_delta_phase_max_deg(delta_phase_max_deg),
      m_enabled(enabled),
      m_random_engine(random_seed),
      m_orientation_deg(0.0),
      m_delta_phase_deg(0.0),
      m_jones_matrix(Eigen::Matrix2cd::Identity())
{
}

OpticalOutputs RandomBirefringence::propagate(const OpticalInputs &input_optical_fields)
{
    const OpticalField &input_optical_field = input_optical_fields.at("in").get();
    OpticalOutputs output_fields;
    if (!m_enabled)
    {
        output_fields.emplace("out",input_optical_field);
        return output_fields;
    }

    //两个偏振共同乘以固定的酉矩阵，逐点总功率和采样网格保持不变。
    OpticalField::Polarization polarization = m_jones_matrix * input_optical_field.polarization();
    output_fields.emplace("out",OpticalField(std::move(polarization),input_optical_field.basic_info()));
    return output_fields;
}

void RandomBirefringence::randomize()
{
    std::uniform_real_distribution<double> orientation_distribution(m_orientation_min_deg,m_orientation_max_deg);
    std::uniform_real_distribution<double> delta_phase_distribution(m_delta_phase_min_deg,m_delta_phase_max_deg);
    m_orientation_deg = orientation_distribution(m_random_engine);
    m_delta_phase_deg = delta_phase_distribution(m_random_engine);

    //转到双折射主轴坐标系，角度约定与EPC一致。
    const double orientation_rad = m_orientation_deg * std::numbers::pi_v<double> / 180.0;
    const double cos_orientation = std::cos(orientation_rad);
    const double sin_orientation = std::sin(orientation_rad);
    Eigen::Matrix2d tf_matrix;
    tf_matrix << cos_orientation, sin_orientation,
                -sin_orientation, cos_orientation;

    //相位差为fi(y)-fi(x)，去掉两个主轴共有的整体相位。
    const double delta_phase_rad = m_delta_phase_deg * std::numbers::pi_v<double> / 180.0;
    Eigen::Matrix2cd delay_matrix;
    delay_matrix << std::polar(1.0,-0.5 * delta_phase_rad), 0.0,
                    0.0, std::polar(1.0,0.5 * delta_phase_rad);
    m_jones_matrix = tf_matrix.transpose() * delay_matrix * tf_matrix;
}

void RandomBirefringence::randomize(std::uint64_t random_seed)
{
    m_random_engine.seed(random_seed);
    randomize();
}

double RandomBirefringence::orientation_deg() const
{
    return m_orientation_deg;
}

void RandomBirefringence::reset()
{
    m_orientation_deg = 0.0;
    m_delta_phase_deg = 0.0;
    m_jones_matrix.setIdentity();
}

double RandomBirefringence::delta_phase_deg() const
{
    return m_delta_phase_deg;
}

const Eigen::Matrix2cd &RandomBirefringence::jones_matrix() const
{
    return m_jones_matrix;
}
