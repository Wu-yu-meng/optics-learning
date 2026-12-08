#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <opencv2/core/persistence.hpp>
#include <sstream>
#include <string>

//各线程分别统计，只有输出汇总时加锁；每个统计窗口输出一次。
class TimingRecorder
{
public:
    using Clock = std::chrono::steady_clock;
    explicit TimingRecorder(const std::string &name, bool enabled = false, double report_interval_ms = 2000.0)
        : m_name(name),m_enabled(enabled),m_report_interval_ms(report_interval_ms)
    {
    }
    TimingRecorder(const TimingRecorder&) = delete;
    TimingRecorder& operator=(const TimingRecorder&) = delete;
    TimingRecorder(TimingRecorder&&) = default;
    TimingRecorder& operator=(TimingRecorder&&) = default;
    ~TimingRecorder()
    {
        flush();
    }

    void configure(const cv::FileNode &config)
    {
        m_enabled = !config.empty() && static_cast<int>(config["enabled"]) != 0;
        m_report_interval_ms = config.empty() || config["report_interval_ms"].empty()
            ? 2000.0 : static_cast<double>(config["report_interval_ms"]);
    }

    bool enabled() const
    {
        return m_enabled;
    }

    void add(const std::string &name, Clock::time_point started, Clock::time_point finished)
    {
        if (!m_enabled)
        {
            return;
        }
        Statistics &statistics = m_statistics[name];
        const double milliseconds = std::chrono::duration<double,std::milli>(finished - started).count();
        ++statistics.count;
        statistics.total_ms += milliseconds;
        statistics.minimum_ms = std::min(statistics.minimum_ms,milliseconds);
        statistics.maximum_ms = std::max(statistics.maximum_ms,milliseconds);
    }

    void finish_sample(std::size_t sequence = 0)
    {
        if (!m_enabled)
        {
            return;
        }
        ++m_window_samples;
        ++m_total_samples;
        m_sequence = sequence;
        if (m_total_samples == 1 ||
            std::chrono::duration<double,std::milli>(Clock::now() - m_last_report).count() >= m_report_interval_ms)
        {
            flush();
        }
    }

    void flush()
    {
        if (!m_enabled || m_statistics.empty())
        {
            return;
        }
        std::ostringstream output;
        output << std::fixed << std::setprecision(3);
        output << "[Timing][" << m_name << "] samples=" << m_window_samples;
        if (m_sequence != 0)
        {
            output << " last_loop=" << m_sequence;
        }
        output << " (milliseconds; nested entries overlap)\n";
        for (const std::pair<const std::string,Statistics> &entry : m_statistics)
        {
            output << "  " << entry.first << " calls=" << entry.second.count
                   << " avg_ms=" << entry.second.total_ms / entry.second.count
                   << " min_ms=" << entry.second.minimum_ms
                   << " max_ms=" << entry.second.maximum_ms << '\n';
        }
        {
            std::lock_guard<std::mutex> lock(output_mutex());
            std::cout << output.str() << std::flush;
        }
        m_statistics.clear();
        m_window_samples = 0;
        m_last_report = Clock::now();
    }

private:
    struct Statistics
    {
        std::size_t count = 0;
        double total_ms = 0.0;
        double minimum_ms = std::numeric_limits<double>::infinity();
        double maximum_ms = 0.0;
    };
    static std::mutex &output_mutex()
    {
        static std::mutex mutex;
        return mutex;
    }
    std::string m_name;
    bool m_enabled;
    double m_report_interval_ms;
    std::map<std::string,Statistics> m_statistics;
    std::size_t m_window_samples = 0;
    std::size_t m_total_samples = 0;
    std::size_t m_sequence = 0;
    Clock::time_point m_last_report = Clock::now();
};
