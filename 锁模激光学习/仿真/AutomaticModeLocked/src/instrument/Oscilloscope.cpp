#include "instrument/Oscilloscope.hpp"
#include <cmath>

namespace
{
    TimeTracePlot::Style plot_style(const Photodetector::Parameters &parameters)
    {
        if (parameters.backend == "empirical")
        {
            return {"Empirical PD / calibrated waveform","Signal","a.u.","reference FWHM",
                1.0 / (parameters.empirical_fwhm_fs * parameters.response_time_scale),{0},{"Signal"},true};
        }
        return {parameters.response_time_scale == 1.0 ? "DET01CFC/M electrical signal (linear RC)"
            : "Virtual PD electrical signal (scaled RC)","Voltage","V","ns",1.0e-6,{0},{"Voltage"},true};
    }
}

Oscilloscope::Oscilloscope(const std::string &name,Photodetector::Parameters parameters,
                           bool profiling_enabled,double report_interval_ms)
    : m_name("虚拟示波器-" + name),m_photodetector(parameters),
      m_plot(plot_style(parameters)),
      m_timings("Instrument." + name,profiling_enabled,report_interval_ms)
{
}

cv::Mat Oscilloscope::measure(size_t loop_count,const OpticalField &optical_field)
{
    const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
    const Photodetector::Measurement measurement = m_photodetector.measure(optical_field,loop_count);
    const TimingRecorder::Clock::time_point measured = TimingRecorder::Clock::now();
    const Photodetector::Parameters &parameters = m_photodetector.parameters();
    std::string summary;
    if (measurement.normalized)
    {
        summary = cv::format("Peak: %.4g a.u.   Samples: %lld   Noise: %d",
            measurement.voltage_v.maxCoeff(),static_cast<long long>(measurement.voltage_v.size()),parameters.noise_bank);
    }
    else
    {
        const double rc_bandwidth_ghz = 1.0e-9 / (2.0 * std::acos(-1.0) * m_photodetector.response_time_s());
        summary = cv::format("Peak: %.4g V   RC: %.3g GHz   Load: %.4g ohm",
            measurement.voltage_v.maxCoeff(),rc_bandwidth_ghz,parameters.load_resistance_ohm);
    }
    cv::Mat image = m_plot.render(loop_count,measurement.voltage_v,measurement.sample_stride_s * 1.0e15,
        measurement.start_time_s * 1.0e15,summary);
    const TimingRecorder::Clock::time_point finished = TimingRecorder::Clock::now();
    m_timings.add("photodetector",started,measured);
    m_timings.add("drawing",measured,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample(loop_count);
    return image;
}

Photodetector::Measurement Oscilloscope::measure(const OpticalField &optical_field) const
{
    return m_photodetector.measure(optical_field);
}

void Oscilloscope::auto_size()
{
    m_plot.auto_size();
}

Photodetector::Measurement Oscilloscope::measure(const OpticalField &optical_field,size_t loop_count) const
{
    return m_photodetector.measure(optical_field,loop_count);
}

void Oscilloscope::reset_noise(unsigned int random_seed)
{
    m_photodetector.reset_noise(random_seed);
}

TimeTracePlot *Oscilloscope::time_plot()
{
    return &m_plot;
}

const std::string &Oscilloscope::name() const
{
    return m_name;
}
