#include "instrument/EmpiricalPhotodetector.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <opencv2/core.hpp>

EmpiricalPhotodetector::EmpiricalPhotodetector(const Photodetector::Parameters &parameters)
    : m_parameters(parameters)
{
    cv::FileStorage model(parameters.empirical_model_path,cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!model.isOpened())
    {
        throw std::runtime_error("[EmpiricalPhotodetector]无法读取标定模型：" + parameters.empirical_model_path);
    }
    const cv::FileNode coefficients = model["fir_unit_dc"];
    m_kernel.resize(coefficients.size());
    Eigen::Index column = 0;
    for (const cv::FileNode &coefficient : coefficients)
    {
        m_kernel(column++) = static_cast<double>(coefficient);
    }
    m_kernel /= m_kernel.sum();
    m_coordinate_step = static_cast<double>(model["coordinate_step"]);
    m_quantization_step = static_cast<double>(model["quantization_step"]);
    double area = 0.0;
    for (const cv::FileNode &coefficient : model["template_unit_peak"])
    {
        area += static_cast<double>(coefficient);
    }
    const double response_area_fs = area * m_coordinate_step * parameters.empirical_fwhm_fs;
    m_power_reference_w = parameters.energy_reference_pj * 1000.0 / response_area_fs;

    const cv::FileNode bank = model["noise_banks"][parameters.noise_bank - 1];
    m_noise_gain = static_cast<double>(bank["gain_for_pulse_generation"]);
    const std::filesystem::path noise_path = std::filesystem::path(parameters.empirical_model_path).parent_path() /
        static_cast<std::string>(bank["runtime_file"]);
    std::ifstream input(noise_path,std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("[EmpiricalPhotodetector]无法读取噪声库，请重新运行标定脚本：" + noise_path.string());
    }
    for (const cv::FileNode &length : bank["record_lengths"])
    {
        std::vector<float> record(static_cast<int>(length));
        input.read(reinterpret_cast<char *>(record.data()),static_cast<std::streamsize>(record.size() * sizeof(float)));
        if (!input)
        {
            throw std::runtime_error("[EmpiricalPhotodetector]噪声库数据不完整：" + noise_path.string());
        }
        m_noise_bank.push_back(std::move(record));
    }
}

void EmpiricalPhotodetector::reset_noise(unsigned int random_seed)
{
    m_parameters.noise_seed = random_seed;
    m_noise.resize(0);
    m_noise_observation_id = std::numeric_limits<size_t>::max();
}

void EmpiricalPhotodetector::prepare_noise(Eigen::Index sample_size,size_t observation_id) const
{
    if (m_noise.size() == sample_size && m_noise_observation_id == observation_id)
    {
        return;
    }
    m_noise.resize(sample_size);
    m_noise_observation_id = observation_id;
    std::seed_seq seed{m_parameters.noise_seed,static_cast<unsigned int>(observation_id),
        static_cast<unsigned int>(static_cast<std::uint64_t>(observation_id) >> 32),
        static_cast<unsigned int>(m_parameters.noise_bank)};
    std::mt19937 random(seed);
    std::uniform_int_distribution<size_t> select_record(0,m_noise_bank.size() - 1);
    for (Eigen::Index first = 0; first < sample_size;)
    {
        const std::vector<float> &record = m_noise_bank[select_record(random)];
        const size_t length = std::min({m_parameters.noise_block_samples,static_cast<size_t>(sample_size - first),record.size()});
        std::uniform_int_distribution<size_t> select_start(0,record.size() - length);
        const size_t start = select_start(random);
        for (size_t index = 0; index < length; ++index)
        {
            m_noise(first++) = static_cast<double>(record[start + index]) * m_noise_gain * m_parameters.noise_multiplier;
        }
    }
}

Photodetector::Measurement EmpiricalPhotodetector::measure(const OpticalField &optical_field,size_t observation_id) const
{
    const OpticalField::BasicInfo &info = optical_field.basic_info();
    const OpticalField::Polarization &polarization = optical_field.polarization();
    const Eigen::Index input_size = polarization.cols();
    const double duration_fs = input_size * info.sample_stride;
    const double target_step_fs = m_parameters.empirical_fwhm_fs * m_parameters.response_time_scale * m_coordinate_step;
    const Eigen::Index sample_size = std::min(input_size,std::max<Eigen::Index>(1,
        static_cast<Eigen::Index>(std::ceil(duration_fs / target_step_fs))));
    Photodetector::Measurement measurement;
    measurement.sample_stride_s = duration_fs / sample_size * 1.0e-15;
    measurement.start_time_s = info.start_time * 1.0e-15;
    measurement.normalized = true;

    //每个光功率样本在其区间内保持不变，按重叠区间积分为观测网格上的平均功率。
    //这一步保留总能量，不直接抽点，窄脉冲落在采样间也不会消失。
    Eigen::RowVectorXd power = Eigen::RowVectorXd::Zero(sample_size);
    const double ratio = static_cast<double>(sample_size) / input_size;
    for (Eigen::Index column = 0; column < input_size; ++column)
    {
        const double value = std::norm(polarization(0,column)) + std::norm(polarization(1,column));
        const double first = column * ratio;
        const double end = (column + 1) * ratio;
        const Eigen::Index index = std::min(sample_size - 1,static_cast<Eigen::Index>(first));
        power(index) += value * (std::min(end,static_cast<double>(index + 1)) - first);
        if (end > index + 1 && index + 1 < sample_size)
        {
            power(index + 1) += value * (end - index - 1);
        }
    }
    power /= m_power_reference_w;

    //69点经验核在观测网格上做周期卷积；窗口短于响应时也保留完整的回绕贡献。
    measurement.voltage_v = Eigen::RowVectorXd::Zero(sample_size);
    for (Eigen::Index column = 0; column < m_kernel.size(); ++column)
    {
        const Eigen::Index lag = column % sample_size;
        measurement.voltage_v.segment(lag,sample_size - lag) += m_kernel(column) * power.head(sample_size - lag);
        if (lag != 0)
        {
            measurement.voltage_v.head(lag) += m_kernel(column) * power.tail(lag);
        }
    }
    prepare_noise(sample_size,observation_id);
    measurement.voltage_v += m_noise;
    if (m_parameters.quantize)
    {
        for (Eigen::Index column = 0; column < sample_size; ++column)
        {
            measurement.voltage_v(column) = std::round(measurement.voltage_v(column) / m_quantization_step) * m_quantization_step;
        }
    }
    return measurement;
}
