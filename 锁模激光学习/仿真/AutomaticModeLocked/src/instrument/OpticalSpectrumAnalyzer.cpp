#include "instrument/OpticalSpectrumAnalyzer.hpp"
#include "algorithm/DFT.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace
{
    constexpr double light_speed_nm_thz = 299792.458;//真空光速，nm*THz。
    constexpr int width = 1280, height = 720, left = 135, right = 1230, top = 70, bottom = 620;

    int axis_precision(double minimum,double span)
    {
        const double magnitude = std::max(std::abs(minimum),std::abs(minimum + span));
        return std::clamp(static_cast<int>(std::ceil(std::log10(std::max(magnitude / span,1.0)))) + 3,4,12);
    }

    //在浮点坐标中裁剪后再转换为像素，避免窗外的高峰画到坐标文字上。
    void draw_curve(cv::Mat &image,const std::vector<cv::Point2d> &points)
    {
        std::vector<std::vector<cv::Point>> paths;
        for (std::size_t index = 1; index < points.size(); ++index)
        {
            const cv::Point2d &first = points[index - 1], &second = points[index];
            const cv::Point2d difference = second - first;
            double begin = 0.0, end = 1.0;
            const auto clip = [&](double position,double delta)
            {
                if (delta == 0.0) { return position >= 0.0 && position <= 1.0; }
                const double a = -position / delta, b = (1.0 - position) / delta;
                begin = std::max(begin,std::min(a,b));
                end = std::min(end,std::max(a,b));
                return begin <= end;
            };
            if (!clip(first.x,difference.x) || !clip(first.y,difference.y)) { continue; }
            const auto pixel = [&](double ratio)
            {
                const cv::Point2d point = first + difference * ratio;
                return cv::Point(static_cast<int>(std::lround(std::clamp(point.x,0.0,1.0) * (image.cols - 1))),
                    static_cast<int>(std::lround((1.0 - std::clamp(point.y,0.0,1.0)) * (image.rows - 1))));
            };
            const cv::Point a = pixel(begin), b = pixel(end);
            if (paths.empty() || paths.back().back() != a) { paths.push_back({a}); }
            paths.back().push_back(b);
        }
        const cv::Scalar blue(184,151,111);
        if (!paths.empty()) { cv::polylines(image,paths,false,blue,2,cv::LINE_8); }
        if (points.size() == 1 && points[0].x >= 0.0 && points[0].x <= 1.0 && points[0].y >= 0.0 && points[0].y <= 1.0)
        {
            cv::circle(image,{static_cast<int>(std::lround(points[0].x * (image.cols - 1))),
                static_cast<int>(std::lround((1.0 - points[0].y) * (image.rows - 1)))},2,blue,cv::FILLED,cv::LINE_8);
        }
    }
}

OpticalSpectrumAnalyzer::OpticalSpectrumAnalyzer(const std::string &name,double wavelength_min_nm,
    double wavelength_max_nm,bool normalize,bool profiling_enabled,double report_interval_ms)
    : m_name("虚拟光谱仪-" + name),m_wavelength_min_nm(wavelength_min_nm),m_wavelength_max_nm(wavelength_max_nm),
      m_normalize(normalize),m_timings("Instrument." + name,profiling_enabled,report_interval_ms)
{
    if (!std::isfinite(wavelength_min_nm) || !std::isfinite(wavelength_max_nm) ||
        wavelength_min_nm <= 0.0 || wavelength_max_nm <= wavelength_min_nm)
    {
        throw std::invalid_argument("[OpticalSpectrumAnalyzer]波长范围需要满足0 < wavelength_min_nm < wavelength_max_nm");
    }
}

OpticalSpectrumAnalyzer::Measurement OpticalSpectrumAnalyzer::measure(const OpticalField &optical_field)
{
    const OpticalField::BasicInfo &info = optical_field.basic_info();
    if (!std::isfinite(info.sample_stride) || info.sample_stride <= 0.0 ||
        !std::isfinite(info.center_frequency) || info.center_frequency <= 0.0)
    {
        throw std::invalid_argument("[OpticalSpectrumAnalyzer]采样步长和中心频率需要为正的有限数");
    }
    const DFT::Spectrum spectrum = DFT::forward(optical_field);
    const Eigen::Index sample_size = spectrum.cols();
    const double frequency_step_thz = 1000.0 / (static_cast<double>(sample_size) * info.sample_stride);

    //载波采用exp(-i*omega0*t)，DFT采用负指数，因此实际光频率为f0-f_DFT。
    //按有符号DFT编号从小到大遍历，光频率递减、波长递增；不折叠复包络的正负频率。
    const Eigen::Index first_frequency_index = -sample_size / 2;
    Eigen::Index valid_size = 0;
    while (valid_size < sample_size && info.center_frequency -
        static_cast<double>(first_frequency_index + valid_size) * frequency_step_thz > 0.0)
    {
        ++valid_size;
    }
    Measurement measurement;
    measurement.wavelength_nm.resize(valid_size);
    measurement.power_density_w_per_nm.resize(3,valid_size);
    measurement.frequency_step_thz = frequency_step_thz;
    const double frequency_density_scale = 1.0 / static_cast<double>(sample_size) / static_cast<double>(sample_size) / frequency_step_thz;
    for (Eigen::Index column = 0; column < valid_size; ++column)
    {
        const Eigen::Index frequency_index = first_frequency_index + column;
        const Eigen::Index dft_column = frequency_index < 0 ? frequency_index + sample_size : frequency_index;
        const double frequency_thz = info.center_frequency - static_cast<double>(frequency_index) * frequency_step_thz;
        const double wavelength_nm = light_speed_nm_thz / frequency_thz;
        measurement.wavelength_nm(column) = wavelength_nm;

        //S_f=|FFT(A)|^2/(N^2*df)，积分得到FFT时间窗的平均功率。
        //S_lambda=S_f*|df/dlambda|=S_f*c/lambda^2，从W/THz转换为W/nm。
        const double scale = frequency_density_scale * light_speed_nm_thz / wavelength_nm / wavelength_nm;
        measurement.power_density_w_per_nm(0,column) = std::norm(spectrum(0,dft_column)) * scale;
        measurement.power_density_w_per_nm(1,column) = std::norm(spectrum(1,dft_column)) * scale;
        //正交偏振的功率相加，不把两个复振幅直接相加。
        measurement.power_density_w_per_nm(2,column) = measurement.power_density_w_per_nm(0,column) + measurement.power_density_w_per_nm(1,column);
    }
    return measurement;
}

cv::Mat OpticalSpectrumAnalyzer::measure(size_t loop_count,const OpticalField &optical_field)
{
    const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
    const Measurement measurement = measure(optical_field);
    const TimingRecorder::Clock::time_point measured = TimingRecorder::Clock::now();
    const double *wavelengths = measurement.wavelength_nm.data();
    const Eigen::Index size = measurement.wavelength_nm.size();
    const Eigen::Index visible_first = std::lower_bound(wavelengths,wavelengths + size,m_wavelength_min_nm) - wavelengths;
    const Eigen::Index visible_end = std::upper_bound(wavelengths,wavelengths + size,m_wavelength_max_nm) - wavelengths;
    const double global_peak = measurement.power_density_w_per_nm.row(2).maxCoeff();
    const auto density = [&](Eigen::Index column)
    {
        const double value = measurement.power_density_w_per_nm(2,column);
        return m_normalize ? (global_peak > 0.0 ? value / global_peak : 0.0) : value * 1000.0;
    };
    if (m_auto_size)
    {
        double peak = 0.0;
        for (Eigen::Index column = visible_first; column < visible_end; ++column) { peak = std::max(peak,density(column)); }
        m_y_axis_max = peak > 0.0 ? peak * 1.1 : 1.0;
        m_auto_size = false;
    }

    const cv::Scalar white(255,255,255), black(25,25,25), grid(170,170,170);
    cv::Mat image(height,width,CV_8UC3,white);
    cv::putText(image,"Optical spectrum",{left,35},cv::FONT_HERSHEY_SIMPLEX,0.7,black,1,cv::LINE_AA);
    cv::putText(image,"Round trip: " + std::to_string(loop_count),{995,35},cv::FONT_HERSHEY_SIMPLEX,0.48,black,1,cv::LINE_AA);
    const double wavelength_span = m_wavelength_max_nm - m_wavelength_min_nm;
    const int x_precision = axis_precision(m_wavelength_min_nm,wavelength_span);
    constexpr int x_divisions = 10, y_divisions = 5;
    for (int index = 0; index <= x_divisions; ++index)
    {
        const double ratio = static_cast<double>(index) / x_divisions;
        const int x = left + static_cast<int>(std::lround(ratio * (right - left)));
        for (int y = top; y < bottom; y += 12) { cv::line(image,{x,y},{x,std::min(y + 6,bottom)},grid,1,cv::LINE_8); }
        const std::string label = cv::format("%.*g",x_precision,m_wavelength_min_nm + ratio * wavelength_span);
        const int text_width = cv::getTextSize(label,cv::FONT_HERSHEY_SIMPLEX,0.48,1,nullptr).width;
        cv::putText(image,label,{std::clamp(x - text_width / 2,4,width - text_width - 4),bottom + 28},cv::FONT_HERSHEY_SIMPLEX,0.48,black,1,cv::LINE_AA);
    }
    for (int index = 0; index <= y_divisions; ++index)
    {
        const double ratio = static_cast<double>(index) / y_divisions;
        const int y = bottom - static_cast<int>(std::lround(ratio * (bottom - top)));
        for (int x = left; x < right; x += 12) { cv::line(image,{x,y},{std::min(x + 6,right),y},grid,1,cv::LINE_8); }
        const std::string label = cv::format("%.4g",ratio * m_y_axis_max);
        const int text_width = cv::getTextSize(label,cv::FONT_HERSHEY_SIMPLEX,0.48,1,nullptr).width;
        cv::putText(image,label,{left - text_width - 12,y + 5},cv::FONT_HERSHEY_SIMPLEX,0.48,black,1,cv::LINE_AA);
    }
    cv::rectangle(image,{left,top},{right,bottom},black,1,cv::LINE_8);
    const std::string x_label = "Wavelength (nm)";
    const int x_label_width = cv::getTextSize(x_label,cv::FONT_HERSHEY_SIMPLEX,0.7,2,nullptr).width;
    cv::putText(image,x_label,{(left + right - x_label_width) / 2,690},cv::FONT_HERSHEY_SIMPLEX,0.7,black,2,cv::LINE_AA);
    const std::string y_label = m_normalize ? "Power spectral density (a. u.)" : "Power spectral density (mW/nm)";
    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(y_label,cv::FONT_HERSHEY_SIMPLEX,0.65,2,&baseline);
    cv::Mat text(text_size.height + baseline + 6,text_size.width + 6,CV_8UC3,white), rotated;
    cv::putText(text,y_label,{3,text_size.height + 2},cv::FONT_HERSHEY_SIMPLEX,0.65,black,2,cv::LINE_AA);
    cv::rotate(text,rotated,cv::ROTATE_90_COUNTERCLOCKWISE);
    rotated.copyTo(image(cv::Rect(14,(top + bottom - rotated.rows) / 2,rotated.cols,rotated.rows)));

    //只压缩绘图点，每个像素列保留首尾和极值，不平滑或改动测量频谱。
    std::vector<cv::Point2d> points;
    points.reserve(4 * (right - left + 2));
    const Eigen::Index first = std::max<Eigen::Index>(0,visible_first - 1), end = std::min(size,visible_end + 1);
    for (Eigen::Index column = first; column < end;)
    {
        const double pixel = std::max(0.0,std::floor((wavelengths[column] - m_wavelength_min_nm) / wavelength_span * (right - left)));
        const double next_wavelength = m_wavelength_min_nm + (pixel + 1.0) / (right - left) * wavelength_span;
        const Eigen::Index next = std::max(column + 1,static_cast<Eigen::Index>(std::lower_bound(wavelengths + column,wavelengths + end,next_wavelength) - wavelengths));
        Eigen::Index minimum, maximum;
        const auto values = measurement.power_density_w_per_nm.row(2).segment(column,next - column);
        values.minCoeff(&minimum);
        values.maxCoeff(&maximum);
        std::array<Eigen::Index,4> columns{{column,column + minimum,column + maximum,next - 1}};
        std::sort(columns.begin(),columns.end());
        Eigen::Index previous = -1;
        for (Eigen::Index selected : columns)
        {
            if (selected != previous) { points.emplace_back((wavelengths[selected] - m_wavelength_min_nm) / wavelength_span,density(selected) / m_y_axis_max); }
            previous = selected;
        }
        column = next;
    }
    cv::Mat plot = image(cv::Rect(left,top,right - left + 1,bottom - top + 1));
    draw_curve(plot,points);
    if (visible_first == visible_end)
    {
        cv::putText(image,"No DFT bins in this wavelength range",{left + 20,top + 35},cv::FONT_HERSHEY_SIMPLEX,0.55,black,1,cv::LINE_AA);
    }

    const TimingRecorder::Clock::time_point finished = TimingRecorder::Clock::now();
    m_timings.add("fft_and_density",started,measured);
    m_timings.add("drawing",measured,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample(loop_count);
    return image;
}

void OpticalSpectrumAnalyzer::auto_size()
{
    m_auto_size = true;
}

const std::string& OpticalSpectrumAnalyzer::name() const
{
    return m_name;
}
