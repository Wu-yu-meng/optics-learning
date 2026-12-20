#pragma once
#include "instrument/Instrument.hpp"
#include "instrument/Photodetector.hpp"
#include "instrument/TimeTracePlot.hpp"
#include "profiling/TimingRecorder.hpp"

//虚拟示波器，显示DET01CFC/M负载两端的电压。
class Oscilloscope : public Instrument
{
public:
    explicit Oscilloscope(const std::string &name,Photodetector::Parameters parameters = {},
                         bool profiling_enabled = false,double report_interval_ms = 2000.0);

    cv::Mat measure(size_t loop_count,const OpticalField &optical_field) override;//返回电压图片。
    Photodetector::Measurement measure(const OpticalField &optical_field) const;//返回数值结果。
    Photodetector::Measurement measure(const OpticalField &optical_field,size_t loop_count) const;//按圈号刷新数值观测噪声。
    void reset_noise(unsigned int random_seed);//回合开始时重设观测噪声。
    void auto_size() override;
    TimeTracePlot *time_plot() override;
    const std::string &name() const override;

private:
    std::string m_name;
    Photodetector m_photodetector;
    TimeTracePlot m_plot;
    TimingRecorder m_timings;
};
