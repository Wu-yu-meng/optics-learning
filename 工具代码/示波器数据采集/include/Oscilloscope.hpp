#pragma once
#include <Eigen/Core>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <string>

//一条完整的示波器记录，不对保存的数据进行下采样
struct OscilloscopeData
{
    Eigen::VectorXd voltage_v;
    Eigen::Matrix<std::int16_t,Eigen::Dynamic,1> raw_samples;
    double sample_stride_s = 0;
    double start_time_s = 0;
    double ymult = 0;
    double yzero = 0;
    double yoff = 0;
    std::int64_t capture_started_unix_ns = 0;//电脑开始请求本轮采集的时间
    std::int64_t capture_completed_unix_ns = 0;//电脑收到本轮波形的时间
    double capture_duration_ms = 0;
    std::map<std::string,std::string> settings;//本条记录对应的示波器设置及波形前导
};

class Oscilloscope
{
public:
    Oscilloscope(const std::string &address,std::size_t sample_limit,const std::atomic<bool> &stop);
    ~Oscilloscope();
    Oscilloscope(const Oscilloscope&) = delete;
    Oscilloscope& operator=(const Oscilloscope&) = delete;

    OscilloscopeData get_data();
    const std::string& identity() const;

private:
    void send_command(const std::string &command);
    std::string query(const std::string &command);
    void wait_until_idle();

    int m_device = -1;
    std::size_t m_sample_limit;
    const std::atomic<bool> &m_stop;
    std::string m_identity;
    static constexpr int m_timeout_ms = 2000;
    static constexpr int m_acquisition_timeout_ms = 20000;
};
