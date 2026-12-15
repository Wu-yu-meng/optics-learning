#pragma once
#include "instrument/Instrument.hpp"
#include "profiling/TimingRecorder.hpp"

//虚拟光谱仪，直接测量复光场的傅里叶频谱。
class OpticalSpectrumAnalyzer : public Instrument
{
public:
    struct Measurement
    {
        Eigen::VectorXd wavelength_nm;//按波长从小到大排列，间隔一般不均匀。
        Eigen::Matrix<double,3,Eigen::Dynamic> power_density_w_per_nm;//x、y、total，相对于FFT时间窗的平均功率谱密度。
        double frequency_step_thz;//原始DFT频率步长。
    };

    explicit OpticalSpectrumAnalyzer(const std::string &name,double wavelength_min_nm = 1500.0,
        double wavelength_max_nm = 1600.0,bool normalize = true,bool profiling_enabled = false,double report_interval_ms = 2000.0);
    Measurement measure(const OpticalField &optical_field);//返回未经归一化的数值结果。
    cv::Mat measure(size_t loop_count,const OpticalField &optical_field) override;//白底、蓝线、波长坐标。
    void auto_size() override;//下一次测量时只调整一次纵轴。
    const std::string& name() const override;

private:
    std::string m_name;
    double m_wavelength_min_nm;
    double m_wavelength_max_nm;
    bool m_normalize;//只对绘图进行峰值归一化，不改变数值测量结果。
    bool m_auto_size = true;
    double m_y_axis_max = 1.0;
    TimingRecorder m_timings;
};
