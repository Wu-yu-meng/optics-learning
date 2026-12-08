#include "instrument/VirtualOpticalPowerVisualizer.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <vector>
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
    
    //自适应时调整y轴，否则沿用
    if (m_auto_size.load())
    {
        m_y_axis_max_w = peak_power_w * 1.1;//顶部预留10%空间。
        m_auto_size.store(false);
    }
    const double y_axis_max_w = m_y_axis_max_w;

    //创建画布
    constexpr int width = 1280, height = 720;
    constexpr int left = 105, right = 1235, top = 125, bottom = 605;
    const cv::Scalar background(28, 28, 28), foreground(225, 225, 225), grid(58, 58, 58);
    const cv::Scalar x_color(255, 155, 70), y_color(95, 205, 110), total_color(80, 220, 255);//BGR。
    cv::Mat image(height, width, CV_8UC3, background);

    //基本注解
    cv::putText(image, "Optical field power", {left, 42}, cv::FONT_HERSHEY_SIMPLEX, 0.85, foreground, 2, cv::LINE_AA);
    cv::putText(image, "Round trip: " + std::to_string(loop_count), {left, 77}, cv::FONT_HERSHEY_SIMPLEX, 0.55, foreground, 1, cv::LINE_AA);
    cv::putText(image, cv::format("Peak: %.4g W    Energy: %.4g pJ", peak_power_w, energy_pj), {410, 77}, cv::FONT_HERSHEY_SIMPLEX, 0.55, foreground, 1, cv::LINE_AA);
    cv::putText(image, "Power (W)", {12, top - 18}, cv::FONT_HERSHEY_SIMPLEX, 0.48, foreground, 1, cv::LINE_AA);

    //时间坐标
    const Eigen::Index sample_intervals = measurement.cols() - 1;
    const double time_span_fs = static_cast<double>(sample_intervals) * info.sample_stride;
    constexpr int grid_divisions = 5;
    for (int index = 0; index <= grid_divisions; ++index)
    {
        const double ratio = static_cast<double>(index) / grid_divisions;
        const int x = left + static_cast<int>(ratio * (right - left));
        const int y = bottom - static_cast<int>(ratio * (bottom - top));
        cv::line(image, {x, top}, {x, bottom}, grid, 1, cv::LINE_AA);
        cv::line(image, {left, y}, {right, y}, grid, 1, cv::LINE_AA);
        cv::putText(image, cv::format("%.4g", info.start_time + ratio * time_span_fs), {x - 30, bottom + 27}, cv::FONT_HERSHEY_SIMPLEX, 0.42, foreground, 1, cv::LINE_AA);
        cv::putText(image, cv::format("%.4g", ratio * y_axis_max_w), {12, y + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.42, foreground, 1, cv::LINE_AA);
    }
    cv::rectangle(image, {left, top}, {right, bottom}, foreground, 1, cv::LINE_AA);
    cv::putText(image, "Time (fs)", {(left + right) / 2 - 35, bottom + 57}, cv::FONT_HERSHEY_SIMPLEX, 0.48, foreground, 1, cv::LINE_AA);
    
    //把采样坐标映射为像素坐标。然后绘制
    cv::Mat plot_image = image(cv::Rect(left, top, right - left + 1, bottom - top + 1));
    const int rows[] = {2, 0, 1};
    const cv::Scalar colors[] = {total_color, x_color, y_color};
    const char* labels[] = {"Total", "X", "Y"};
    for (int curve = 0; curve < 3; ++curve)
    {
        std::vector<cv::Point> points;
        points.reserve(static_cast<std::size_t>(std::min<Eigen::Index>(measurement.cols(),4 * (right - left + 1))));
        Eigen::Index first = 0;
        while (first < measurement.cols())
        {
            //同一像素列只绘制首尾和极值点，保留窄脉冲，避免重复绘制大量重合线段。
            const int x = static_cast<int>(first * (right - left) / sample_intervals);
            const Eigen::Index end = std::min<Eigen::Index>(measurement.cols(),
                (static_cast<Eigen::Index>(x + 1) * sample_intervals + right - left - 1) / (right - left));
            Eigen::Index minimum = first, maximum = first;
            for (Eigen::Index column = first + 1; column < end; ++column)
            {
                if (measurement(rows[curve],column) < measurement(rows[curve],minimum))
                {
                    minimum = column;
                }
                if (measurement(rows[curve],column) > measurement(rows[curve],maximum))
                {
                    maximum = column;
                }
            }
            std::array<Eigen::Index,4> columns{{first,minimum,maximum,end - 1}};
            std::sort(columns.begin(),columns.end());//按采样先后绘制，保留相邻像素列之间的连接关系。
            Eigen::Index previous = -1;
            for (Eigen::Index column : columns)
            {
                if (column == previous)
                {
                    continue;
                }
                const double ratio = measurement(rows[curve],column) / y_axis_max_w;
                const int y = bottom - static_cast<int>(ratio * (bottom - top));
                const cv::Point point{x,y - top};//子图像使用相对绘图区左上角的坐标。
                if (points.empty() || points.back() != point)
                {
                    points.push_back(point);
                }
                previous = column;
            }
            first = end;
        }
        cv::polylines(plot_image, points, false, colors[curve], curve == 0 ? 2 : 1, cv::LINE_AA);

        const int legend_x = left + curve * 130;
        cv::line(image, {legend_x, 687}, {legend_x + 30, 687}, colors[curve], 2, cv::LINE_AA);
        cv::putText(image, labels[curve], {legend_x + 40, 692}, cv::FONT_HERSHEY_SIMPLEX, 0.48, foreground, 1, cv::LINE_AA);
    }
    cv::putText(image, cv::format("Y scale: %.4g W", y_axis_max_w), {650, 692}, cv::FONT_HERSHEY_SIMPLEX, 0.46, foreground, 1, cv::LINE_AA);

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
    m_auto_size.store(true);
};

const std::string& VirtualOpticalPowerVisualizer::name() const
{
    return m_name;
}
