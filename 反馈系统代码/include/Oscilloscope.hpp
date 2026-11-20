#pragma once
#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <optional>
#include <string>

//示波器波形数据
struct OscilloscopeData
{
    Eigen::VectorXd voltage_v;//电压采样值，单位V
    double sample_stride_s;//采样间隔，单位s
    double start_time_s;//采样起始时间，单位s
};

//仅保存在内存中的单轮耗时；固定容量避免计时过程中动态分配。
struct OscilloscopeStageTiming
{
    const char *name = "";
    double milliseconds = 0;
    bool failed = false;
};

struct OscilloscopeOperationTiming
{
    double milliseconds = 0;
    std::size_t calls = 0;
};

struct OscilloscopePollingTimings
{
    bool started = false;
    double total_ms = 0;
    OscilloscopeOperationTiming acquisition_query;
    OscilloscopeOperationTiming trigger_query;
    OscilloscopeOperationTiming force_command;
    OscilloscopeOperationTiming sleep;
};

struct OscilloscopeTimings
{
    std::array<OscilloscopeStageTiming, 32> stages{};
    std::size_t count = 0;
    OscilloscopePollingTimings before_force;
    OscilloscopePollingTimings after_force;
    int force_count = 0;
    int last_acquisition_state = -1;
    bool saw_running = false;
    bool saw_armed = false;//本轮启动后是否观察到预触发采集，避免把残留READY当成本轮就绪
    std::string last_trigger_state = "未查询";
};

class Oscilloscope
{
public:
    Oscilloscope();
    ~Oscilloscope();
    Oscilloscope(const Oscilloscope&) = delete;
    Oscilloscope& operator=(const Oscilloscope&) = delete;
    OscilloscopeData get_data();//启动新一轮采集，最多强制触发一次并等待完成，返回波形
    const OscilloscopeTimings &last_timings() const noexcept { return m_last_timings; }
    //时基、记录长度、采集模式或CH1垂直设置改变后，需重新读取换算参数。
    void clear_waveform_parameter_cache() noexcept { m_waveform_parameters.reset(); }
private:
    struct WaveformParameters
    {
        double sample_stride_s;
        double start_time_s;
        double vscale;
        double voff;
        double vpos;
    };
    std::optional<WaveformParameters> m_waveform_parameters;
    OscilloscopeTimings m_last_timings;
    OscilloscopeData acquire_data();//完成单次采集和CH1波形读取
    void resume_run();//恢复CH1、AUTO触发和连续RUN
    void wait_until_idle(const std::string &stage);//轮询处理状态，避免留下超时的*OPC?应答
    void send_command(const std::string &command);//发送SCPI指令
    std::string query(const std::string &command);//发送查询指令并读取应答
    int m_device = -1;//示波器连接句柄，-1表示尚未连接或已释放
    static constexpr int m_timeout_ms = 2000;//通信超时，单位ms
    static constexpr int m_acquisition_timeout_ms = 20000;//采集等待上限，独立于单条通信超时
    static constexpr int m_sample_limit = 1000;//读取采样点数上限
};
