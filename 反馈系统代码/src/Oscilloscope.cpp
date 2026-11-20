#include "Oscilloscope.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <lxi.h>
#include <stdexcept>
#include <thread>

namespace
{
//细分轮询中的单项累计耗时，分别计入首次强制触发前后两个阶段。
class PollingOperationTimer
{
public:
    explicit PollingOperationTimer(OscilloscopeOperationTiming *timing) : m_timing(timing)
    {
        if (m_timing)
        {
            ++m_timing->calls;
            m_start = Clock::now();
        }
    }
    ~PollingOperationTimer()
    {
        if (m_timing)
        {
            m_timing->milliseconds += std::chrono::duration<double, std::milli>(Clock::now() - m_start).count();
        }
    }
private:
    using Clock = std::chrono::steady_clock;
    OscilloscopeOperationTiming *m_timing;
    Clock::time_point m_start;
};

class PollingWindowTimer
{
public:
    explicit PollingWindowTimer(OscilloscopePollingTimings &timings) : m_timings(timings) {}
    ~PollingWindowTimer() { stop(); }
    void start()
    {
        m_start = Clock::now();
        m_running = true;
        m_timings.started = true;
    }
    void stop()
    {
        if (m_running)
        {
            m_timings.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - m_start).count();
            m_running = false;
        }
    }
private:
    using Clock = std::chrono::steady_clock;
    OscilloscopePollingTimings &m_timings;
    Clock::time_point m_start;
    bool m_running = false;
};

//阶段结束时只记录时间，统一交给main在单轮总计时结束后打印。
class AcquisitionTimer
{
public:
    AcquisitionTimer(OscilloscopeTimings &timings, const char *name)
        : m_timings(timings), m_name(name), m_start(Clock::now()),
          m_exceptions(std::uncaught_exceptions()) {}

    ~AcquisitionTimer()
    {
        record(Clock::now(), std::uncaught_exceptions() > m_exceptions);
    }

    void next(const char *name)
    {
        const auto now = Clock::now();
        record(now, false);
        m_name = name;
        m_start = now;
    }

private:
    using Clock = std::chrono::steady_clock;
    void record(Clock::time_point now, bool failed)
    {
        if (m_timings.count < m_timings.stages.size())
        {
            m_timings.stages[m_timings.count++] = {
                m_name, std::chrono::duration<double, std::milli>(now - m_start).count(), failed};
        }
    }

    OscilloscopeTimings &m_timings;
    const char *m_name;
    Clock::time_point m_start;
    int m_exceptions;
};
}

Oscilloscope::Oscilloscope()
{
    //初始化并连接示波器
    if (::lxi_init() < 0)
    {
        throw std::runtime_error("LXI通信库初始化失败");
    }
    //仅在初始化身份查询失败时重建会话，不在采集过程中重发查询或重采波形。
    constexpr int connect_attempts = 3;
    for (int attempt = 1; attempt <= connect_attempts; ++attempt)
    {
        try
        {
            m_device = ::lxi_connect("192.168.1.3",0,"inst0",m_timeout_ms,VXI11);
            if (m_device < 0)
            {
                throw std::runtime_error("无法建立到192.168.1.3的VXI-11会话");
            }
            const std::string identity = query("*IDN?");
            if (identity.find(',') == std::string::npos)
            {
                throw std::runtime_error("*IDN? 返回的设备身份格式异常：" + identity);
            }
            //身份查询成功后再输出前缀，避免失败时和外层报错拼在同一行。
            std::cout << "[Oscilloscope] " << identity << std::endl;
            break;
        }
        catch (const std::exception &error)
        {
            if (m_device >= 0)
            {
                ::lxi_disconnect(m_device);
                m_device = -1;
            }
            if (attempt == connect_attempts)
            {
                throw std::runtime_error("示波器初始化连接失败（已尝试" +
                                         std::to_string(connect_attempts) + "次）：" + error.what());
            }
            std::cerr << "[Oscilloscope] 初始化连接第" << attempt << "次失败："
                      << error.what() << "；将重新建立会话" << std::endl;
            std::this_thread::sleep_for(std::chrono::milliseconds(200 * attempt));
        }
    }

    try
    {
        //设置CH1的波形传输范围和格式
        send_command("HEADER OFF");//去除前缀
        send_command("SELECT:CH1 ON");//显示1通道
        send_command("DATA:SOURCE CH1");//读取1通道
        send_command("DATA:START 1");//从记录中的第一个点开始读1
        send_command("DATA:STOP " + std::to_string(m_sample_limit));//读取点数上限，不改变硬件记录长度
        send_command("DATA:ENCDG SRIBINARY");//指定编码方式为SRIBINARY
        send_command("DATA:WIDTH 2");//每个点占16位

        //临时诊断：同一连接只在初始化时读回一次，不向100轮采集循环添加查询。
        //这些设置没有被acquire_data改写；用于区分记录时长、采集模式和设备准备开销。
        constexpr struct
        {
            const char *label;
            const char *command;
        } settings[] = {
            {"采集模式", "ACQUIRE:MODE?"},
            {"平均次数(仅平均模式生效)", "ACQUIRE:NUMAVG?"},
            {"硬件记录长度(点)", "HORIZONTAL:RECORDLENGTH?"},
            {"时基(s/div)", "HORIZONTAL:SCALE?"},
            {"水平位置(%，延迟关闭时生效)", "HORIZONTAL:POSITION?"},
            {"水平延迟模式", "HORIZONTAL:DELAY:MODE?"},
            {"水平延迟(s，延迟开启时生效)", "HORIZONTAL:DELAY:TIME?"},
            {"触发释抑参数", "TRIGGER:A:HOLDOFF?"},
            {"B触发", "TRIGGER:B:STATE?"},
        };
        std::string configuration = "[Oscilloscope] 采集配置（初始化仅读取一次）：";
        bool first_setting = true;
        for (const auto &setting : settings)
        {
            std::string value = query(setting.command);
            const auto end = value.find_last_not_of(" \t\r\n");
            value.resize(end == std::string::npos ? 0 : end + 1);
            if (!first_setting) configuration += "，";
            configuration += setting.label;
            configuration += '=';
            configuration += value;
            first_setting = false;
        }
        std::cout << configuration << std::endl;
    }
    catch (...)
    {
        ::lxi_disconnect(m_device);
        m_device = -1;
        throw;
    }
}

Oscilloscope::~Oscilloscope()
{
    if (m_device >= 0)
    {
        ::lxi_disconnect(m_device);
    }
}

OscilloscopeData Oscilloscope::get_data()
{
    m_last_timings = {};
    try
    {
        OscilloscopeData data = acquire_data();
        //resume_run();
        return data;
    }
    catch (...)
    {
        try
        {
            //resume_run();
        }
        catch (const std::exception &error)
        {
            std::cerr << "[Oscilloscope] 恢复连续RUN失败：" << error.what() << std::endl;
        }
        throw;
    }
}

OscilloscopeData Oscilloscope::acquire_data()
{
    AcquisitionTimer timer(m_last_timings, "停止及配置采集");
    send_command("ACQUIRE:STATE OFF");
    //先确认上一轮RUN已经停止，再修改本轮配置。
    wait_until_idle("停止上一轮采集");
    send_command("TRIGGER:A:MODE NORMAL");//禁止AUTO超时自动触发
    send_command("TRIGGER:A:TYPE EDGE");//边沿触发
    send_command("TRIGGER:A:EDGE:SOURCE CH1");//保留当前代码选择的CH1触发源
    send_command("TRIGGER:A:LEVEL:CH1 5.16");//CH1自然触发电平，不限制TRIGGER FORCE
    send_command("ACQUIRE:STOPAFTER SEQUENCE");
    wait_until_idle("单次采集配置");
    timer.next("启动至本轮首次ARMED");
    send_command("ACQUIRE:STATE ON");
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(m_acquisition_timeout_ms);
    auto &last_trigger_state = m_last_timings.last_trigger_state;
    auto &force_count = m_last_timings.force_count;
    auto &saw_armed = m_last_timings.saw_armed;
    PollingWindowTimer before_window(m_last_timings.before_force);
    PollingWindowTimer after_window(m_last_timings.after_force);
    before_window.start();
    while (true)
    {
        auto &polling = force_count > 0 ? m_last_timings.after_force : m_last_timings.before_force;
        int acquisition_state;
        {
            PollingOperationTimer operation(&polling.acquisition_query);
            acquisition_state = std::stoi(query("ACQUIRE:STATE?"));
        }
        m_last_timings.last_acquisition_state = acquisition_state;
        m_last_timings.saw_running = m_last_timings.saw_running || acquisition_state != 0;
        if (acquisition_state == 0 && force_count == 1)
        {
            break;
        }
        if (acquisition_state == 0 && saw_armed)
        {
            throw std::runtime_error("本轮采集在软件强制触发前已停止，未读取波形；请检查是否发生了自然触发或手动停止");
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            send_command("ACQUIRE:STATE OFF");
            const char *stage = force_count == 1 ? "一次强制触发后等待采集完成" :
                                (saw_armed ? "已观察到本轮ARMED，等待READY" : "等待本轮ARMED");
            throw std::runtime_error(std::string("软件触发采集超时（阶段=") + stage + "，等待上限=" +
                                     std::to_string(m_acquisition_timeout_ms) +
                                     " ms，ACQUIRE:STATE=" + std::to_string(acquisition_state) +
                                     "，本轮观察到ARMED=" + (saw_armed ? "是" : "否") +
                                     "，最后查询到TRIGGER:STATE=" + last_trigger_state +
                                     "，强制触发指令发送次数=" + std::to_string(force_count) + "）");
        }
        //每轮最多发送一次强制触发；发送后仅等待采集结束，不再查询触发状态或补发。
        if (force_count == 0)
        {
            std::string trigger_state;
            {
                PollingOperationTimer operation(&polling.trigger_query);
                trigger_state = query("TRIGGER:STATE?");
            }
            const auto end = trigger_state.find_last_not_of(" \t\r\n");
            if (end != std::string::npos)
            {
                trigger_state.resize(end + 1);
            }
            last_trigger_state = trigger_state;
            if (trigger_state == "ARMED" && !saw_armed)
            {
                saw_armed = true;
                //仅在首次观察到ARMED时分段，不增加查询或等待，也不改变触发条件。
                timer.next("本轮首次ARMED至READY及强制触发");
            }
            //STATE ON后的首个READY可能仍属于上一轮；先观察本轮ARMED，再接受READY。
            //启动过程中读到的旧STATE=0也不作为采集完成，不在尚未运行时发送FORCE。
            if (acquisition_state != 0 && saw_armed && trigger_state == "READY")
            {
                {
                    PollingOperationTimer operation(&polling.force_command);
                    send_command("TRIGGER FORCE");
                }
                force_count = 1;
                before_window.stop();
                timer.next("首次强制触发后采集等待及轮询");
                after_window.start();
            }
        }
        {
            auto &sleep_timing = force_count > 0 ? m_last_timings.after_force.sleep
                                                : m_last_timings.before_force.sleep;
            PollingOperationTimer operation(&sleep_timing);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    before_window.stop();
    after_window.stop();
    timer.next("采集后同步及选择CH1");
    //采集停止后，等待波形处理完成再读数据。
    wait_until_idle("采集后波形处理");

    //明确读取CH1。
    send_command("DATA:SOURCE CH1");

    //同一对象仅首次查询；全部查询和校验成功后才提交缓存，避免复用半份参数。
    if (!m_waveform_parameters)
    {
        WaveformParameters parameters{};
        timer.next("首次查询及缓存波形参数");
        parameters.sample_stride_s = std::stod(query("WFMOUTPRE:XINCR?"));
        parameters.start_time_s = std::stod(query("WFMOUTPRE:XZERO?"));
        parameters.vscale = std::stod(query("WFMOUTPRE:YMULT?"));
        parameters.voff = std::stod(query("WFMOUTPRE:YZERO?"));
        parameters.vpos = std::stod(query("WFMOUTPRE:YOFF?"));
        if (!std::isfinite(parameters.sample_stride_s) || parameters.sample_stride_s <= 0 ||
            !std::isfinite(parameters.start_time_s) || !std::isfinite(parameters.vscale) ||
            parameters.vscale == 0 || !std::isfinite(parameters.voff) || !std::isfinite(parameters.vpos))
        {
            throw std::runtime_error("波形换算参数无效，未更新缓存");
        }
        m_waveform_parameters = parameters;
    }
    const auto &parameters = *m_waveform_parameters;
    OscilloscopeData oscilloscope_data;
    oscilloscope_data.sample_stride_s = parameters.sample_stride_s;
    oscilloscope_data.start_time_s = parameters.start_time_s;
    //V = (raw - vpos) * vscale + voff
    const double vscale = parameters.vscale;
    const double voff = parameters.voff;
    const double vpos = parameters.vpos;

    //接收波形数据并解析采样点数
    timer.next("波形传输");
    send_command("CURVE?");
    Eigen::Matrix<char,Eigen::Dynamic,1> response(m_sample_limit * 2 + 64);
    const int received = ::lxi_receive(m_device,response.data(),static_cast<int>(response.size() - 1),m_timeout_ms);
    if (received <= 0)
    {
        throw std::runtime_error("CURVE? 波形接收超时或失败");
    }
    timer.next("数据解析及电压换算");
    if (received < 3 || response(0) != '#' || response(1) < '1' || response(1) > '9')
    {
        throw std::runtime_error("CURVE? 读取失败或返回的波形数据头无效");
    }
    const int length_digits = response(1) - '0';
    if (received < 2 + length_digits)
    {
        throw std::runtime_error("波形数据头不完整");
    }
    const int data_bytes = std::stoi(std::string(response.data() + 2,static_cast<std::size_t>(length_digits)));
    if (data_bytes <= 0 || data_bytes > m_sample_limit * 2 || data_bytes % 2 != 0 ||
        received - 2 - length_digits < data_bytes)
    {
        throw std::runtime_error("波形数据长度无效或接收不完整");
    }
    const Eigen::Index sample_size = data_bytes / 2;
    const char *sample_data = response.data() + 2 + length_digits;

    //按小端顺序读取有符号整数采样值
    Eigen::Matrix<std::int16_t,Eigen::Dynamic,1> raw_samples(sample_size);
    for (Eigen::Index index = 0; index < sample_size; ++index)
    {
        const std::uint16_t low_byte = static_cast<unsigned char>(sample_data[index * 2]);
        const std::uint16_t high_byte = static_cast<unsigned char>(sample_data[index * 2 + 1]);
        const std::uint16_t value = static_cast<std::uint16_t>(low_byte | (high_byte << 8));
        raw_samples(index) = std::bit_cast<std::int16_t>(value);
    }

    //将原始采样值换算为电压
    oscilloscope_data.voltage_v = ((raw_samples.cast<double>().array() - vpos) * vscale + voff).matrix();

    return oscilloscope_data;
}

void Oscilloscope::resume_run()
{
    AcquisitionTimer timer(m_last_timings, "恢复连续RUN");
    send_command("ACQUIRE:STATE OFF");
    send_command("TRIGGER:A:TYPE EDGE");
    send_command("TRIGGER:A:EDGE:SOURCE CH1");
    send_command("TRIGGER:A:MODE AUTO");
    send_command("ACQUIRE:STOPAFTER RUNSTOP");
    send_command("ACQUIRE:STATE ON");
}

void Oscilloscope::wait_until_idle(const std::string &stage)
{
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(m_acquisition_timeout_ms);
    //BUSY?返回当前状态，不像*OPC?那样一直等待操作完成后才生成应答。
    while (true)
    {
        const int busy = std::stoi(query("BUSY?"));
        if (busy == 0)
        {
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            throw std::runtime_error(stage + "超时，BUSY=" + std::to_string(busy));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void Oscilloscope::send_command(const std::string &command)
{
    const std::string message = command + '\n';
    if (::lxi_send(m_device,message.data(),static_cast<int>(message.size()),m_timeout_ms) !=
        static_cast<int>(message.size()))
    {
        throw std::runtime_error("示波器指令发送失败：" + command);
    }
}

std::string Oscilloscope::query(const std::string &command)
{
    send_command(command);
    std::string response(1024,'\0');
    const int received = ::lxi_receive(m_device,response.data(),static_cast<int>(response.size() - 1),m_timeout_ms);
    if (received <= 0)
    {
        throw std::runtime_error("示波器读取失败：" + command +
                                 "；可能为通信超时或VXI-11会话失效，请结合通信库错误码判断");
    }
    response.resize(static_cast<std::size_t>(received));
    return response;
}
