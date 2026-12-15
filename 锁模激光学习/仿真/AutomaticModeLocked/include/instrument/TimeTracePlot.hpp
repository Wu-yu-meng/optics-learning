#pragma once
#include <Eigen/Core>
#include <atomic>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

//时域仪器共用的绘图和观察窗，只处理显示，不改变测量数据。
class TimeTracePlot
{
public:
    struct Style
    {
        std::string title = "Optical field power";
        std::string axis_label = "Power";
        std::string unit = "W";
        std::string time_unit = "fs";
        double time_scale = 1.0;//将fs转换为显示单位。
        std::vector<int> rows{2,0,1};
        std::vector<std::string> labels{"Total","X","Y"};
        bool fit_negative = false;//电信号AUTO保留负向下冲和基线起伏。
    };

    TimeTracePlot();
    explicit TimeTracePlot(Style style);
    cv::Mat render(size_t loop_count,const Eigen::Ref<const Eigen::MatrixXd> &measurement,
                   double sample_stride_fs,double start_time_fs,const std::string &summary);
    void auto_size();//下一帧按当前时间窗调整一次纵轴。
    void zoom_time(double factor,double anchor);
    void zoom_amplitude(double factor,double anchor);
    void pan_view(double time_fraction,double amplitude_fraction);
    void reset_view();

private:
    Style m_style;
    std::atomic<bool> m_auto_size = true;
    double m_y_axis_min = 0.0;
    double m_y_axis_span = 1.0;
    double m_time_center = 0.5;
    double m_time_span = 1.0;
    double m_min_time_span = 1.0e-9;
};
