#include "instrument/VirtualOpticalPowerVisualizer.hpp"
#include <Eigen/Core>
#include <cmath>
#include <opencv2/imgproc.hpp>

VirtualOpticalPowerVisualizer::VirtualOpticalPowerVisualizer(const std::string& name, bool profiling_enabled, double report_interval_ms)
    : m_name("虚拟光功率器-" + name),
      m_timings("Instrument." + name,profiling_enabled,report_interval_ms)
{
}

cv::Mat VirtualOpticalPowerVisualizer::measure(size_t loop_count, const OpticalField &optical_field)
{
    const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
    //获取x,y,total功率采样。
    Eigen::Matrix<double, 3, Eigen::Dynamic> measurement = measure(optical_field);
    const TimingRecorder::Clock::time_point measured = TimingRecorder::Clock::now();


    //计算峰值功率和总能量
    const auto& info = optical_field.basic_info();
    const double peak_power_w = measurement.row(2).maxCoeff();
    const double energy_pj = measurement.row(2).sum() * info.sample_stride * 1.0e-3;//W*fs转换为pJ。

    cv::Mat image = m_plot.render(loop_count,measurement,info.sample_stride,info.start_time,
        cv::format("Peak: %.4g W    Window energy: %.4g pJ",peak_power_w,energy_pj));

    //返回图像，由外部可视化管理器负责显示和处理按键。
    const TimingRecorder::Clock::time_point finished = TimingRecorder::Clock::now();
    m_timings.add("measurement",started,measured);
    m_timings.add("drawing",measured,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample(loop_count);
    return image;
}


Eigen::Matrix<double, 3, Eigen::Dynamic> VirtualOpticalPowerVisualizer::measure(const OpticalField &optical_field)
{
    //准备输出容器x,y,total
    Eigen::Matrix<double, 3, Eigen::Dynamic> measurement(3, optical_field.polarization().cols());

    //遍历进行计算
    const auto& polarization = optical_field.polarization();
    for (size_t i = 0; i < optical_field.basic_info().sample_size; i++)
    {
        measurement(0, i) = std::norm(polarization(0, i));
        measurement(1, i) = std::norm(polarization(1, i));
        measurement(2, i) = measurement(0, i) + measurement(1, i);
    }

    return measurement;
}

void VirtualOpticalPowerVisualizer::auto_size()
{
    m_plot.auto_size();
};

void VirtualOpticalPowerVisualizer::zoom_time(double factor,double anchor)
{
    m_plot.zoom_time(factor,anchor);
}

void VirtualOpticalPowerVisualizer::zoom_power(double factor,double anchor)
{
    m_plot.zoom_amplitude(factor,anchor);
}

void VirtualOpticalPowerVisualizer::pan_view(double time_fraction,double power_fraction)
{
    m_plot.pan_view(time_fraction,power_fraction);
}

void VirtualOpticalPowerVisualizer::reset_view()
{
    m_plot.reset_view();
}

const std::string& VirtualOpticalPowerVisualizer::name() const
{
    return m_name;
}

TimeTracePlot *VirtualOpticalPowerVisualizer::time_plot()
{
    return &m_plot;
}
