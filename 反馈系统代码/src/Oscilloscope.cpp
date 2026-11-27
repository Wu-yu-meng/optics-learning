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
        send_command("HEADER OFF");//去除前缀

        //初始化时停止原有采集，统一设置单次采集和AUTO触发
        if (std::stoi(query("ACQUIRE:STATE?")) != 0)
        {
            //原有采集可能正以NORMAL等待触发，先恢复AUTO再停止
            send_command("TRIGGER:A:MODE AUTO;:ACQUIRE:STATE OFF");
            wait_until_idle("停止初始采集");
        }
        send_command("ACQUIRE:STOPAFTER SEQUENCE");
        send_command("TRIGGER:A:MODE AUTO");

        //设置CH1的波形传输范围和格式
        send_command("SELECT:CH1 ON");//显示1通道
        send_command("DATA:SOURCE CH1");//读取1通道
        send_command("DATA:START 1");//从记录中的第一个点开始读1
        send_command("DATA:STOP " + std::to_string(m_sample_limit));//读取点数上限，不改变硬件记录长度
        send_command("DATA:ENCDG SRIBINARY");//指定编码方式为SRIBINARY
        send_command("DATA:WIDTH 2");//每个点占16位

        //临时诊断：同一连接只在初始化时读回一次，不向100轮采集循环添加查询。
        //用于区分记录时长、采集模式和设备准备开销，运行中的状态以超时诊断为准。
        constexpr struct
        {
            const char *label;
            const char *command;
        } settings[] = {
            {"采集模式", "ACQUIRE:MODE?"},
            {"触发模式", "TRIGGER:A:MODE?"},
            {"停止方式", "ACQUIRE:STOPAFTER?"},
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
    try
    {
        return acquire_data();
    }
    catch (...)
    {
        //采集失败时停止本轮，保留原始异常，不返回未完成的波形
        try
        {
            send_command("TRIGGER:A:MODE AUTO;:ACQUIRE:STATE OFF");
        }
        catch (const std::exception &error)
        {
            std::cerr << "[Oscilloscope] 采集失败后停止指令发送失败：" << error.what() << std::endl;
        }
        throw;
    }
}

OscilloscopeData Oscilloscope::acquire_data()
{
    //启动后重新设置AUTO，避免单次采集切回NORMAL后一直等待信号触发
    //两条根路径指令合并发送，按顺序执行，固定配置仍只在初始化时设置
    send_command("ACQUIRE:STATE ON;:TRIGGER:A:MODE AUTO");
    wait_until_idle("本轮单次采集");//等待本轮采集完成后再读取波形

    //同一对象仅首次查询；全部查询和校验成功后才提交缓存，避免复用半份参数。
    if (!m_waveform_parameters)
    {
        WaveformParameters parameters{};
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
    send_command("CURVE?");
    Eigen::Matrix<char,Eigen::Dynamic,1> response(m_sample_limit * 2 + 64);
    const int received = ::lxi_receive(m_device,response.data(),static_cast<int>(response.size() - 1),m_timeout_ms);
    if (received <= 0)
    {
        throw std::runtime_error("CURVE? 波形接收超时或失败");
    }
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

void Oscilloscope::wait_until_idle(const std::string &stage)
{
    const auto deadline = std::chrono::steady_clock::now() +std::chrono::milliseconds(m_acquisition_timeout_ms);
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
            //超时时读回采集和触发状态，区分等待触发与其他未完成操作
            std::string reason = stage + "超时，BUSY=" + std::to_string(busy);
            try
            {
                const std::string acquisition_state = query("ACQUIRE:STATE?");
                const std::string trigger_state = query("TRIGGER:STATE?");
                const std::string trigger_mode = query("TRIGGER:A:MODE?");
                reason += "，ACQUIRE:STATE=" + acquisition_state.substr(0,acquisition_state.find_first_of("\r\n"));
                reason += "，TRIGGER:STATE=" + trigger_state.substr(0,trigger_state.find_first_of("\r\n"));
                reason += "，TRIGGER:A:MODE=" + trigger_mode.substr(0,trigger_mode.find_first_of("\r\n"));
            }
            catch (const std::exception &error)
            {
                reason += "，读取超时状态失败：" + std::string(error.what());
            }
            throw std::runtime_error(reason);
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
