#include "Oscilloscope.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <lxi.h>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
std::int64_t unix_time_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
}

Oscilloscope::Oscilloscope(const std::string &address,std::size_t sample_limit,const std::atomic<bool> &stop)
    : m_sample_limit(sample_limit),m_stop(stop)
{
    if (::lxi_init() < 0)
    {
        throw std::runtime_error("LXI通信库初始化失败");
    }
    m_device = ::lxi_connect(address.c_str(),0,"inst0",m_timeout_ms,VXI11);
    if (m_device < 0)
    {
        throw std::runtime_error("无法连接示波器：" + address);
    }

    try
    {
        m_identity = query("*IDN?");
        send_command("HEADER OFF");

        //先结束原来的采集，再统一使用AUTO单次采集
        send_command("TRIGGER:A:MODE AUTO;:ACQUIRE:STATE OFF");
        wait_until_idle();
        send_command("ACQUIRE:STOPAFTER SEQUENCE");
        send_command("TRIGGER:A:MODE AUTO");
        send_command("SELECT:CH1 ON");
        send_command("DATA:SOURCE CH1");
        send_command("DATA:START 1");
        send_command("DATA:ENCDG SRIBINARY");
        send_command("DATA:WIDTH 2");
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
        //在持有连接的采集线程中停止采集并断开连接
        const std::string command = "ACQUIRE:STATE OFF\n";
        ::lxi_send(m_device,command.data(),static_cast<int>(command.size()),m_timeout_ms);
        ::lxi_disconnect(m_device);
    }
}

OscilloscopeData Oscilloscope::get_data()
{
    OscilloscopeData data;
    data.capture_started_unix_ns = unix_time_ns();
    const auto started = std::chrono::steady_clock::now();

    //启动后重新设置AUTO，沿用已验证的单次采集流程
    send_command("ACQUIRE:STATE ON;:TRIGGER:A:MODE AUTO");
    wait_until_idle();
    if (m_stop.load())
    {
        throw std::runtime_error("采集已停止");
    }

    //记录当前设置，不改变面板上的时基、垂直量程和硬件记录长度
    const std::pair<const char*,const char*> settings[] = {
        {"record_length","HORIZONTAL:RECORDLENGTH?"},
        {"horizontal_scale_s_per_div","HORIZONTAL:SCALE?"},
        {"horizontal_position_percent","HORIZONTAL:POSITION?"},
        {"horizontal_delay_mode","HORIZONTAL:DELAY:MODE?"},
        {"horizontal_delay_s","HORIZONTAL:DELAY:TIME?"},
        {"acquisition_mode","ACQUIRE:MODE?"},
        {"average_count","ACQUIRE:NUMAVG?"},
        {"trigger_mode","TRIGGER:A:MODE?"},
        {"trigger_type","TRIGGER:A:TYPE?"},
        {"trigger_edge_source","TRIGGER:A:EDGE:SOURCE?"},
        {"trigger_level_ch1_v","TRIGGER:A:LEVEL:CH1?"},
        {"ch1_scale_v_per_div","CH1:SCALE?"},
        {"ch1_offset_v","CH1:OFFSET?"},
        {"ch1_position_div","CH1:POSITION?"},
        {"ch1_coupling","CH1:COUPLING?"},
        {"ch1_termination_ohm","CH1:TERMINATION?"},
        {"ch1_bandwidth_hz","CH1:BANDWIDTH?"},
        {"ch1_probe_gain","CH1:PROBE:GAIN?"},
    };
    for (const auto &setting : settings)
    {
        data.settings.emplace(setting.first,query(setting.second));
    }

    const std::size_t record_length = std::stoull(data.settings.at("record_length"));
    const std::size_t requested_points = m_sample_limit == 0 ? record_length :
        std::min(record_length,m_sample_limit);
    if (requested_points == 0 ||
        requested_points > static_cast<std::size_t>((std::numeric_limits<int>::max() - 64) / 2))
    {
        throw std::runtime_error("记录长度超出可接收范围");
    }
    send_command("DATA:STOP " + std::to_string(requested_points));

    //每条记录重新读取换算参数，允许在两次记录之间调整示波器面板
    data.settings.emplace("waveform_preamble",query("WFMOUTPRE?"));
    data.settings.emplace("waveform_id",query("WFMOUTPRE:WFID?"));
    data.settings.emplace("point_format",query("WFMOUTPRE:PT_FMT?"));
    if (data.settings.at("point_format") != "Y")
    {
        throw std::runtime_error("当前不是YT波形，请将示波器采集模式设为Sample，不使用Peak Detect或Envelope");
    }
    data.sample_stride_s = std::stod(query("WFMOUTPRE:XINCR?"));
    data.start_time_s = std::stod(query("WFMOUTPRE:XZERO?"));
    data.ymult = std::stod(query("WFMOUTPRE:YMULT?"));
    data.yzero = std::stod(query("WFMOUTPRE:YZERO?"));
    data.yoff = std::stod(query("WFMOUTPRE:YOFF?"));
    if (!std::isfinite(data.sample_stride_s) || data.sample_stride_s <= 0 ||
        !std::isfinite(data.start_time_s) || !std::isfinite(data.ymult) || data.ymult == 0 ||
        !std::isfinite(data.yzero) || !std::isfinite(data.yoff))
    {
        throw std::runtime_error("示波器波形换算参数无效");
    }

    //VXI-11接收整条消息，再按IEEE488.2块头给出的长度解析
    send_command("CURVE?");
    std::vector<char> response(requested_points * 2 + 64);
    const int received = ::lxi_receive(m_device,response.data(),static_cast<int>(response.size()),m_timeout_ms);
    if (received < 3 || response[0] != '#' || response[1] < '1' || response[1] > '9')
    {
        throw std::runtime_error("CURVE?接收失败或波形块头无效");
    }
    const int length_digits = response[1] - '0';
    if (received < 2 + length_digits)
    {
        throw std::runtime_error("波形块头接收不完整");
    }
    const std::size_t data_bytes = std::stoull(std::string(response.data() + 2,length_digits));
    if (data_bytes == 0 || data_bytes % 2 != 0 || data_bytes > requested_points * 2 ||
        static_cast<std::size_t>(received - 2 - length_digits) < data_bytes)
    {
        throw std::runtime_error("波形数据长度无效或接收不完整");
    }
    const Eigen::Index sample_size = static_cast<Eigen::Index>(data_bytes / 2);
    const char *sample_data = response.data() + 2 + length_digits;
    data.raw_samples.resize(sample_size);
    for (Eigen::Index index = 0; index < sample_size; ++index)
    {
        const std::uint16_t low = static_cast<unsigned char>(sample_data[index * 2]);
        const std::uint16_t high = static_cast<unsigned char>(sample_data[index * 2 + 1]);
        const std::uint16_t value = static_cast<std::uint16_t>(low | (high << 8));
        data.raw_samples(index) = std::bit_cast<std::int16_t>(value);
    }
    data.voltage_v = ((data.raw_samples.cast<double>().array() - data.yoff) * data.ymult + data.yzero).matrix();
    data.capture_completed_unix_ns = unix_time_ns();
    data.capture_duration_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return data;
}

const std::string& Oscilloscope::identity() const
{
    return m_identity;
}

void Oscilloscope::send_command(const std::string &command)
{
    if (m_stop.load())
    {
        throw std::runtime_error("采集已停止");
    }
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
    std::string response(16384,'\0');
    const int received = ::lxi_receive(m_device,response.data(),static_cast<int>(response.size()),m_timeout_ms);
    if (received <= 0)
    {
        throw std::runtime_error("示波器查询失败：" + command);
    }
    response.resize(static_cast<std::size_t>(received));
    const std::size_t end = response.find_last_not_of(" \t\r\n");
    response.resize(end == std::string::npos ? 0 : end + 1);
    return response;
}

void Oscilloscope::wait_until_idle()
{
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(m_acquisition_timeout_ms);
    while (!m_stop.load())
    {
        if (std::stoi(query("BUSY?")) == 0)
        {
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            throw std::runtime_error("本轮单次采集超时，BUSY=1");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("采集已停止");
}
