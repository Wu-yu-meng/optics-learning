#include "construction/InitOpticalField.hpp"
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>
#include <utility>

OpticalField init_gauss_optical_field(const cv::FileNode &basic_config)
{
    //读取科学常数和高斯初始光场的配置。
    const cv::FileNode scientific_constants = basic_config["scientific_constants"];
    const cv::FileNode gaussian_config = basic_config["init_gauss_optical_field"];

    //生成高斯光场所需的参数配置
    const double light_speed_m_per_s = static_cast<double>(scientific_constants["light_speed"]);//光速m/s
    const double wave_length_nm = static_cast<double>(gaussian_config["wave_length_nm"]);//波长nm
    const double sample_stride_fs = static_cast<double>(gaussian_config["sample_stride_fs"]);//采样步长fs
    const std::size_t sample_size = static_cast<std::size_t>(static_cast<int>(gaussian_config["sample_size"]));//采样数目
    const double fwhm_time_fs = static_cast<double>(gaussian_config["fwhm_time_fs"]);//fwhm的时间跨度
    const double peak_power_w = static_cast<double>(gaussian_config["peak_power_w"]);//峰值功率W
    const double polarization_angle_rad = static_cast<double>(gaussian_config["polarization_angle_deg"]) * std::numbers::pi_v<double> / 180.0;//x、y偏振分量的振幅分配角
    const double relative_phase_rad = static_cast<double>(gaussian_config["relative_phase_deg"]) * std::numbers::pi_v<double> / 180.0;//y分量相对x分量的相位差
    const double start_time_fs = -static_cast<double>(sample_size / 2) * sample_stride_fs;//第一个采样点的时间（时间窗口以t=0为中心：对于4096点、1 fs步长，起点为-2048 fs）。
    const double center_frequency_thz = light_speed_m_per_s / wave_length_nm * 1.0e-3;//中心频率f[THz] = c[m/s] / lambda[nm] * 10^-3。

    
    //计算偏振队列
    OpticalField::Polarization polarization(2, static_cast<Eigen::Index>(sample_size));
    const double x_projection = std::cos(polarization_angle_rad);//x分量投影系数
    const double y_projection = std::sin(polarization_angle_rad);//y分量投影系数
    const std::complex<double> y_relative_phase = std::polar(1.0, relative_phase_rad);//y与x的相位差
    const double peak_amplitude_sqrt_w = std::sqrt(peak_power_w);//|A(t)|^2=P(t)，复包络振幅单位为sqrt(W)

    for (std::size_t i = 0; i < sample_size; i++)
    {
        //计算采样时刻
        const double time_fs = start_time_fs + static_cast<double>(i) * sample_stride_fs;

        //A(t)=A0*exp[-2*ln(2)*t^2/tau^2]，tau是光强的半高全宽。
        //计算采样时刻的包络值
        const double envelope_sqrt_w = peak_amplitude_sqrt_w * std::exp(-2.0 * std::log(2.0) * time_fs * time_fs / (fwhm_time_fs * fwhm_time_fs));

        //包络值分解到两个方向，同时以x分量为0基准，为y方向添加相位。
        const Eigen::Index column = static_cast<Eigen::Index>(i);
        polarization(0, column) = envelope_sqrt_w * x_projection;
        polarization(1, column) = envelope_sqrt_w * y_projection * y_relative_phase;
    }

    //光场的基础信息
    OpticalField::BasicInfo basic_info{
        .center_frequency = center_frequency_thz,
        .wave_length = wave_length_nm,
        .sample_stride = sample_stride_fs,
        .sample_size = sample_size,
        .start_time = start_time_fs
    };

    return OpticalField(std::move(polarization), basic_info);
}

OpticalField init_noise_optical_field(const cv::FileNode &basic_config)
{
    return init_noise_optical_field(basic_config,static_cast<std::uint64_t>(static_cast<double>(basic_config["init_noise_optical_field"]["random_seed"])));
}

OpticalField init_noise_optical_field(const cv::FileNode &basic_config,std::uint64_t random_seed)
{
    //噪声和高斯光场共用采样网格，保持传播、反馈和模型导出的采样参数一致。
    const cv::FileNode scientific_constants = basic_config["scientific_constants"];
    const cv::FileNode sampling_config = basic_config["init_gauss_optical_field"];
    const cv::FileNode noise_config = basic_config["init_noise_optical_field"];

    //生成随机噪声光场所需的参数配置
    const double light_speed_m_per_s = static_cast<double>(scientific_constants["light_speed"]);//光速m/s
    const double wave_length_nm = static_cast<double>(sampling_config["wave_length_nm"]);//波长nm
    const double sample_stride_fs = static_cast<double>(sampling_config["sample_stride_fs"]);//采样步长fs
    const std::size_t sample_size = static_cast<std::size_t>(static_cast<int>(sampling_config["sample_size"]));//采样数目
    const double noise_energy_pj = static_cast<double>(noise_config["noise_energy_pj"]);//两个偏振方向的总噪声能量pJ
    const double start_time_fs = -static_cast<double>(sample_size / 2) * sample_stride_fs;//第一个采样点的时间
    const double center_frequency_thz = light_speed_m_per_s / wave_length_nm * 1.0e-3;//中心频率THz

    //两个偏振方向的实部和虚部分别独立抽样，生成当前采样带宽内的复高斯白噪声。
    std::mt19937_64 random_engine(random_seed);
    std::normal_distribution<double> normal_distribution(0.0,1.0);
    OpticalField::Polarization polarization(2,static_cast<Eigen::Index>(sample_size));
    for (std::size_t i = 0; i < sample_size; i++)
    {
        for (Eigen::Index row = 0; row < 2; row++)
        {
            const double real = normal_distribution(random_engine);
            const double imag = normal_distribution(random_engine);
            polarization(row,static_cast<Eigen::Index>(i)) = std::complex<double>(real,imag);
        }
    }

    //E[pJ]=sum(|Ax|^2+|Ay|^2)*dt[fs]*10^-3，将窗口内的总能量归一化到配置值。
    const double raw_energy_pj = polarization.squaredNorm() * sample_stride_fs * 1.0e-3;
    polarization *= std::sqrt(noise_energy_pj / raw_energy_pj);

    //光场的基础信息
    OpticalField::BasicInfo basic_info{
        .center_frequency = center_frequency_thz,
        .wave_length = wave_length_nm,
        .sample_stride = sample_stride_fs,
        .sample_size = sample_size,
        .start_time = start_time_fs
    };

    return OpticalField(std::move(polarization), basic_info);
}
