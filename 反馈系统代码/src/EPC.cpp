#include "EPC.hpp"
#include <cctype>
#include <cstdio>
#include <fcntl.h>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <termios.h>
#include <unistd.h>

EPC::EPC()
    : m_serial_fd(::open("/dev/ttyUSB0",O_RDWR | O_NOCTTY | O_CLOEXEC))
{
    if (m_serial_fd < 0)
    {
        std::perror("[EPC]打开串口失败");
        return;
    }

    //115200波特率、8个数据位、无校验、1个停止位，关闭流控
    termios settings{};
    ::tcgetattr(m_serial_fd,&settings);
    ::cfmakeraw(&settings);
    ::cfsetispeed(&settings,B115200);
    ::cfsetospeed(&settings,B115200);
    settings.c_cflag |= CLOCAL | CREAD;
    settings.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS);
    settings.c_cc[VMIN] = 0;
    settings.c_cc[VTIME] = 20;//读取等待时间2秒
    if (::tcsetattr(m_serial_fd,TCSANOW,&settings) < 0)
    {
        std::perror("[EPC]设置串口失败");
        ::close(m_serial_fd);
        m_serial_fd = -1;
        return;
    }
    ::tcflush(m_serial_fd,TCIOFLUSH);
    std::cout << "[EPC]已打开 /dev/ttyUSB0，115200 8N1" << std::endl;
}

EPC::~EPC()
{
    if (m_serial_fd >= 0)
    {
        ::close(m_serial_fd);
    }
}

std::vector<Send2EPC> EPC::initial_data()
{
    return {{'A',0},{'B',0},{'C',0},{'D',0}};
}

bool EPC::set_EPC(const std::vector<Send2EPC> &send_data)
{
    //发送前统一检查数值，避免部分通道已设置后才发现越界
    for (const Send2EPC &single_send_data : send_data)
    {
        if (single_send_data.val < 0 || single_send_data.val > 32767)
        {
            throw std::runtime_error("[EPC]设置值超出范围：" + std::string(1,single_send_data.command) + '=' + std::to_string(single_send_data.val) + "，允许范围为0~32767");
        }
    }

    if (m_serial_fd < 0)
    {
        return false;
    }

    for (const Send2EPC &single_send_data : send_data)
    {
        if (!this->send_data(single_send_data) || !receive_data(single_send_data))
        {
            return false;
        }
    }
    return true;
}

bool EPC::send_data(const Send2EPC &single_send_data)
{
    //指令以ASCII发送，实际结尾是一个换行字节0x0a
    const std::string command = std::string(1,single_send_data.command) + std::to_string(single_send_data.val) + '\n';
    std::size_t sent_size = 0;
    while (sent_size < command.size())
    {
        const ssize_t written = ::write(m_serial_fd,command.data() + sent_size,command.size() - sent_size);
        if (written <= 0)
        {
            std::perror("[EPC]发送失败");
            return false;
        }
        sent_size += static_cast<std::size_t>(written);
    }
    //std::cout << "[EPC TX] " << single_send_data.command << single_send_data.val << "\\n" << std::endl;
    return true;
}

bool EPC::receive_data(const Send2EPC &expected_data)
{
    //读取到换行符为一帧，打印原始应答
    std::string response;
    while (true)
    {
        char byte;
        const ssize_t received = ::read(m_serial_fd,&byte,1);
        if (received == 0)
        {
            std::cout << "[EPC]等待应答超时" << std::endl;
            return false;
        }
        if (received < 0)
        {
            std::perror("[EPC]接收失败");
            return false;
        }
        response += byte;
        if (byte == '\n')
        {
            break;
        }
    }
    
    //std::cout << "[EPC RX] " << response << std::flush;
    
    //按设备手册解析status、ch和val，ch兼容数字通道及M、S等特殊指令
    static const std::regex reply_pattern(R"reply("status"\s*:\s*(-?\d+)\s*,\s*"ch"\s*:\s*"?([1-4MSE])"?\s*,\s*"val"\s*:\s*(-?\d+))reply");
    std::smatch matched;
    if (!std::regex_search(response,matched,reply_pattern))
    {
        std::cout << "[EPC]应答格式与手册不符" << std::endl;
        return false;
    }
    const FromEPC received_data{std::stoi(matched[1].str()),matched[2].str()[0],std::stoi(matched[3].str())};
    const char command = static_cast<char>(std::toupper(static_cast<unsigned char>(expected_data.command)));
    const char expected_channel = command >= 'A' && command <= 'D' ? static_cast<char>('1' + command - 'A') : command;
    const bool success = received_data.status == 0 && received_data.ch == expected_channel && received_data.val == expected_data.val;
    //std::cout << "[EPC]应答核对：" << (success ? "成功" : "失败") << std::endl;
    return success;
}
