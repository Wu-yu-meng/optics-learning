#pragma once
#include "communication/OpticalField.hpp"
#include "instrument/Instrument.hpp"
#include "profiling/TimingRecorder.hpp"
#include <atomic>
#include <string>
#include<opencv2/opencv.hpp>


//虚拟光功率器（虚拟器件）
//直接获取原始的光功率
class VirtualOpticalPowerVisualizer : public Instrument
{
public:
    explicit VirtualOpticalPowerVisualizer(const std::string& name, bool profiling_enabled = false,
                                          double report_interval_ms = 2000.0);//保存“虚拟光器”加传入的名称。
    
    //返回绘制好的图片
    cv::Mat measure(size_t loop_count,const OpticalField &optical_field) override;
    
    //直接返回电场的平方p_x,p_y,p_total
    Eigen::Matrix<double, 3, Eigen::Dynamic> measure(const OpticalField &optical_field);
    
    void auto_size() override;//自适应画幅
    void zoom_time(double factor,double anchor);//以画面中的相对横坐标为中心缩放时间窗。
    void zoom_power(double factor,double anchor);//以画面中的相对功率坐标为中心缩放纵轴。
    void pan_view(double time_fraction,double power_fraction);//按当前量程的比例平移观察窗。
    void reset_view();//恢复一个采样窗口，并重新AUTO。
    const std::string& name() const override;//获取仪器名称，用作窗口名称。

private:
    std::string m_name;//仪器名称。
    std::atomic<bool> m_auto_size = true;//是否自适应画幅
    double m_y_axis_min_w = 0.0;//观察窗的功率下限。
    double m_y_axis_span_w = 1.0;//观察窗的功率跨度。
    double m_time_center = 0.5;//时间中心，相对于原始采样窗口的起点和周期。
    double m_time_span = 1.0;//显示多少个原始采样窗口，超出部分周期性重复。
    double m_min_time_span = 1.0e-9;//测量后更新为两个采样间隔，避免放大超过采样分辨率。
    TimingRecorder m_timings;
};
