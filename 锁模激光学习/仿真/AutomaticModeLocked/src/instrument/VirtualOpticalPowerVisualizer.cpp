#include "instrument/VirtualOpticalPowerVisualizer.hpp"
#include "instrument/OpticalPowerPlot.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace
{
    using Measurement = Eigen::Matrix<double,3,Eigen::Dynamic>;

    Eigen::Index periodic_column(Eigen::Index column,Eigen::Index size)
    {
        const Eigen::Index remainder = column % size;
        return remainder < 0 ? remainder + size : remainder;
    }

    int axis_precision(double minimum,double span)
    {
        const double magnitude = std::max(std::abs(minimum),std::abs(minimum + span));
        return std::clamp(static_cast<int>(std::ceil(std::log10(std::max(magnitude / span,1.0)))) + 3,4,12);
    }

    //只引用原始测量数据。扩窗时复用每小段的极值，不复制或重复扫描整段光场。
    class PeriodicPower
    {
    public:
        struct Extrema
        {
            Eigen::Index minimum;
            Eigen::Index maximum;
        };

        PeriodicPower(const Measurement &measurement,int row,bool cache)
            : m_measurement(measurement),m_row(row),m_size(measurement.cols()),
              m_block_size((m_size + optical_power_plot::right - optical_power_plot::left - 1)
                           / (optical_power_plot::right - optical_power_plot::left))
        {
            if (cache)
            {
                m_full = {0,0};
                for (Eigen::Index first = 0; first < m_size; first += m_block_size)
                {
                    Extrema block{first,first};
                    const Eigen::Index end = std::min(m_size,first + m_block_size);
                    for (Eigen::Index column = first; column < end; ++column)
                    {
                        include(block,column,column);
                    }
                    m_blocks.push_back(block);
                    include(m_full,block.minimum,block.minimum);
                    include(m_full,block.maximum,block.maximum);
                }
            }
        }

        double value(Eigen::Index column) const
        {
            return m_measurement(m_row,periodic_column(column,m_size));
        }

        double interpolate(double sample) const
        {
            const Eigen::Index column = static_cast<Eigen::Index>(std::floor(sample));
            return value(column) + (sample - column) * (value(column + 1) - value(column));
        }

        Extrema extrema(Eigen::Index first,Eigen::Index end) const
        {
            Extrema result{first,first};
            const Eigen::Index count = end - first;
            if (count >= m_size && !m_blocks.empty())
            {
                result.minimum = first + periodic_column(m_full.minimum - first,m_size);
                result.maximum = first + periodic_column(m_full.maximum - first,m_size);
                return result;
            }

            //连续区间最多检查一个周期，负时间也按相同的周期规则索引。
            end = first + std::min(count,m_size);
            for (Eigen::Index column = first; column < end;)
            {
                const Eigen::Index native = periodic_column(column,m_size);
                const Eigen::Index block_end = std::min(m_size,native + m_block_size);
                if (!m_blocks.empty() && native % m_block_size == 0 && block_end - native <= end - column)
                {
                    const Extrema &block = m_blocks[static_cast<std::size_t>(native / m_block_size)];
                    include(result,column + block.minimum - native,column + block.maximum - native);
                    column += block_end - native;
                }
                else
                {
                    include(result,column,column);
                    ++column;
                }
            }
            return result;
        }

    private:
        void include(Extrema &result,Eigen::Index minimum,Eigen::Index maximum) const
        {
            if (value(minimum) < value(result.minimum))
            {
                result.minimum = minimum;
            }
            if (value(maximum) > value(result.maximum))
            {
                result.maximum = maximum;
            }
        }

        const Measurement &m_measurement;
        int m_row;
        Eigen::Index m_size;
        Eigen::Index m_block_size;
        Extrema m_full{0,0};
        std::vector<Extrema> m_blocks;
    };

    //先在浮点功率坐标中裁剪，再转换为像素，放大观察底部时也不会让高峰坐标溢出。
    void draw_curve(cv::Mat &image,const std::vector<cv::Point2d> &points,const cv::Scalar &color,int thickness)
    {
        std::vector<std::vector<cv::Point>> paths;
        for (std::size_t index = 1; index < points.size(); ++index)
        {
            const cv::Point2d &first = points[index - 1];
            const cv::Point2d &second = points[index];
            double begin = 0.0, end = 1.0;
            const double difference = second.y - first.y;
            if (difference == 0.0)
            {
                if (first.y < 0.0 || first.y > 1.0)
                {
                    continue;
                }
            }
            else
            {
                const double lower = -first.y / difference;
                const double upper = (1.0 - first.y) / difference;
                begin = std::max(begin,std::min(lower,upper));
                end = std::min(end,std::max(lower,upper));
                if (begin > end)
                {
                    continue;
                }
            }
            const cv::Point clipped_first{
                static_cast<int>(std::lround(first.x + begin * (second.x - first.x))),
                static_cast<int>(std::lround((1.0 - std::clamp(first.y + begin * difference,0.0,1.0)) * (image.rows - 1)))};
            const cv::Point clipped_second{
                static_cast<int>(std::lround(first.x + end * (second.x - first.x))),
                static_cast<int>(std::lround((1.0 - std::clamp(first.y + end * difference,0.0,1.0)) * (image.rows - 1)))};
            if (paths.empty() || paths.back().back() != clipped_first)
            {
                paths.push_back({clipped_first});
            }
            paths.back().push_back(clipped_second);
        }
        if (!paths.empty())
        {
            cv::polylines(image,paths,false,color,thickness,cv::LINE_AA);
        }
    }
}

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

    using namespace optical_power_plot;
    //DFT对应的重复周期是N*dt，末点到下一窗口首点之间仍相隔一个dt。
    const double period_fs = static_cast<double>(measurement.cols()) * info.sample_stride;
    m_min_time_span = 2.0 / static_cast<double>(measurement.cols());
    m_time_span = std::max(m_time_span,m_min_time_span);
    const double first_sample = (m_time_center - m_time_span / 2.0) * measurement.cols();
    const double sample_span = m_time_span * measurement.cols();
    const Eigen::Index first_column = static_cast<Eigen::Index>(std::floor(first_sample));
    const Eigen::Index end_column = static_cast<Eigen::Index>(std::ceil(first_sample + sample_span)) + 1;
    
    //自适应时调整y轴，否则沿用
    if (m_auto_size.load())
    {
        const PeriodicPower total(measurement,2,false);
        const PeriodicPower::Extrema visible = total.extrema(static_cast<Eigen::Index>(std::ceil(first_sample)),
            static_cast<Eigen::Index>(std::floor(first_sample + sample_span)) + 1);
        const double visible_peak = std::max({total.value(visible.maximum),total.interpolate(first_sample),
            total.interpolate(first_sample + sample_span)});
        m_y_axis_min_w = 0.0;
        m_y_axis_span_w = std::max(visible_peak * 1.1,1.0e-12);//当前时间窗顶部预留10%空间。
        m_auto_size.store(false);
    }
    const double y_axis_span_w = m_y_axis_span_w;

    //创建画布
    const cv::Scalar background(28, 28, 28), foreground(225, 225, 225), grid(58, 58, 58);
    const cv::Scalar x_color(255, 155, 70), y_color(95, 205, 110), total_color(80, 220, 255);//BGR。
    cv::Mat image(height, width, CV_8UC3, background);

    //基本注解
    cv::putText(image, "Optical field power", {left, 42}, cv::FONT_HERSHEY_SIMPLEX, 0.85, foreground, 2, cv::LINE_AA);
    cv::putText(image, "Round trip: " + std::to_string(loop_count), {left, 77}, cv::FONT_HERSHEY_SIMPLEX, 0.55, foreground, 1, cv::LINE_AA);
    cv::putText(image, cv::format("Peak: %.4g W    Window energy: %.4g pJ", peak_power_w, energy_pj), {410, 77}, cv::FONT_HERSHEY_SIMPLEX, 0.5, foreground, 1, cv::LINE_AA);
    cv::putText(image, cv::format("Repeat: %.4g fs", period_fs), {975, 77}, cv::FONT_HERSHEY_SIMPLEX, 0.43, foreground, 1, cv::LINE_AA);
    cv::putText(image, "Power (W)", {12, top - 18}, cv::FONT_HERSHEY_SIMPLEX, 0.48, foreground, 1, cv::LINE_AA);
    for (std::size_t index = 0; index < button_labels.size(); ++index)
    {
        const int x = left + static_cast<int>(index) * button_stride;
        cv::rectangle(image,cv::Rect(x,button_top,button_width,button_height),grid,1,cv::LINE_AA);
        cv::putText(image,button_labels[index],{x + 10,button_top + 18},cv::FONT_HERSHEY_SIMPLEX,0.43,foreground,1,cv::LINE_AA);
    }

    //时间坐标
    const double start_time_fs = info.start_time + first_sample * info.sample_stride;
    const double time_span_fs = sample_span * info.sample_stride;
    const int time_precision = axis_precision(start_time_fs,time_span_fs);
    const int power_precision = axis_precision(m_y_axis_min_w,y_axis_span_w);
    constexpr int grid_divisions = 5;
    for (int index = 0; index <= grid_divisions; ++index)
    {
        const double ratio = static_cast<double>(index) / grid_divisions;
        const int x = left + static_cast<int>(ratio * (right - left));
        const int y = bottom - static_cast<int>(ratio * (bottom - top));
        cv::line(image, {x, top}, {x, bottom}, grid, 1, cv::LINE_AA);
        cv::line(image, {left, y}, {right, y}, grid, 1, cv::LINE_AA);
        const std::string time_label = cv::format("%.*g",time_precision,start_time_fs + ratio * time_span_fs);
        const int label_width = cv::getTextSize(time_label,cv::FONT_HERSHEY_SIMPLEX,0.42,1,nullptr).width;
        cv::putText(image,time_label,{std::clamp(x - label_width / 2,4,width - label_width - 4),bottom + 27},cv::FONT_HERSHEY_SIMPLEX,0.42,foreground,1,cv::LINE_AA);
        cv::putText(image, cv::format("%.*g", power_precision, m_y_axis_min_w + ratio * y_axis_span_w), {12, y + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.42, foreground, 1, cv::LINE_AA);
    }
    cv::rectangle(image, {left, top}, {right, bottom}, foreground, 1, cv::LINE_AA);
    cv::putText(image, "Time (fs)", {(left + right) / 2 - 35, bottom + 57}, cv::FONT_HERSHEY_SIMPLEX, 0.48, foreground, 1, cv::LINE_AA);

    //拼接边界始终位于start_time+k*N*dt，与普通坐标网格使用不同颜色的竖向虚线。
    const cv::Scalar boundary_color(100,140,205);
    const double first_period = std::ceil(m_time_center - m_time_span / 2.0);
    const double last_period = std::floor(m_time_center + m_time_span / 2.0);
    for (double period = first_period; period <= last_period; period += 1.0)
    {
        const int x = left + static_cast<int>(std::lround((period - m_time_center + m_time_span / 2.0) / m_time_span * (right - left)));
        if (x <= left || x >= right)
        {
            continue;
        }
        for (int y = top + 1; y < bottom; y += 12)
        {
            cv::line(image,{x,y},{x,std::min(y + 6,bottom - 1)},boundary_color,1,cv::LINE_AA);
        }
    }
    
    //把采样坐标映射为像素坐标。然后绘制
    cv::Mat plot_image = image(cv::Rect(left, top, right - left + 1, bottom - top + 1));
    const int rows[] = {2, 0, 1};
    const cv::Scalar colors[] = {total_color, x_color, y_color};
    const char* labels[] = {"Total", "X", "Y"};
    for (int curve = 0; curve < 3; ++curve)
    {
        const PeriodicPower power(measurement,rows[curve],m_time_span > 1.0);
        std::vector<cv::Point2d> points;
        points.reserve(4 * (right - left + 3));
        Eigen::Index first = first_column;
        while (first < end_column)
        {
            //同一像素列只绘制首尾和极值点，保留窄脉冲，避免重复绘制大量重合线段。
            const int x = std::max(0,static_cast<int>(std::floor((first - first_sample) / sample_span * (right - left))));
            const Eigen::Index end = std::min(end_column,std::max(first + 1,
                static_cast<Eigen::Index>(std::ceil(first_sample + static_cast<double>(x + 1) / (right - left) * sample_span))));
            const PeriodicPower::Extrema extrema = power.extrema(first,end);
            std::array<Eigen::Index,4> columns{{first,extrema.minimum,extrema.maximum,end - 1}};
            std::sort(columns.begin(),columns.end());//按采样先后绘制，保留相邻像素列之间的连接关系。
            Eigen::Index previous = first - 1;
            for (Eigen::Index column : columns)
            {
                if (column == previous)
                {
                    continue;
                }
                const double ratio = (power.value(column) - m_y_axis_min_w) / y_axis_span_w;
                const cv::Point2d point{(column - first_sample) / sample_span * (right - left),ratio};
                if (points.empty() || points.back() != point)
                {
                    points.push_back(point);
                }
                previous = column;
            }
            first = end;
        }
        draw_curve(plot_image,points,colors[curve],curve == 0 ? 2 : 1);

        const int legend_x = left + curve * 130;
        cv::line(image, {legend_x, 687}, {legend_x + 30, 687}, colors[curve], 2, cv::LINE_AA);
        cv::putText(image, labels[curve], {legend_x + 40, 692}, cv::FONT_HERSHEY_SIMPLEX, 0.48, foreground, 1, cv::LINE_AA);
    }
    cv::putText(image, cv::format("Y: [%.*g, %.*g] W", power_precision, m_y_axis_min_w, power_precision, m_y_axis_min_w + y_axis_span_w), {600, 692}, cv::FONT_HERSHEY_SIMPLEX, 0.43, foreground, 1, cv::LINE_AA);
    cv::line(image,{1000,687},{1030,687},boundary_color,1,cv::LINE_AA);
    cv::putText(image,"Tile boundary",{1040,692},cv::FONT_HERSHEY_SIMPLEX,0.43,foreground,1,cv::LINE_AA);
    cv::putText(image,"T left/right: shift time window | Y up/down: shift power range | AUTO: fit | RESET: full window",{left,715},cv::FONT_HERSHEY_SIMPLEX,0.38,foreground,1,cv::LINE_AA);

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

void VirtualOpticalPowerVisualizer::zoom_time(double factor,double anchor)
{
    const double span = std::clamp(m_time_span * factor,m_min_time_span,64.0);
    m_time_center += (anchor - 0.5) * (m_time_span - span);
    m_time_span = span;
}

void VirtualOpticalPowerVisualizer::zoom_power(double factor,double anchor)
{
    const double span = std::clamp(m_y_axis_span_w * factor,1.0e-15,1.0e15);
    m_y_axis_min_w += anchor * (m_y_axis_span_w - span);
    m_y_axis_span_w = span;
}

void VirtualOpticalPowerVisualizer::pan_view(double time_fraction,double power_fraction)
{
    m_time_center += time_fraction * m_time_span;
    m_y_axis_min_w += power_fraction * m_y_axis_span_w;
}

void VirtualOpticalPowerVisualizer::reset_view()
{
    m_time_center = 0.5;
    m_time_span = 1.0;
    auto_size();
}

const std::string& VirtualOpticalPowerVisualizer::name() const
{
    return m_name;
}
