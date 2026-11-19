#pragma once
#include <string>
#include <vector>

//发给EPC的数据
struct Send2EPC
{
    char command;//指令类型：A、B、C、D控制通道，S切换输入模式，M设置输出脉宽
    int val;//A~D为DAC值0~32767，S为0时使用内部DAC、正数时使用外部输入，M为脉宽计数（每单位2微秒）
};

//从EPC收到的数据
struct FromEPC
{
    int status;//设备返回的执行状态，0表示没有错误
    char ch;//应答类型：'1'~'4'表示通道，'M'、'S'表示特殊指令，'E'表示指令错误
    int val;//设备应答中的val值
};

class EPC
{
public:
    EPC();
    ~EPC();
    EPC(const EPC&) = delete;
    EPC& operator=(const EPC&) = delete;
    static std::vector<Send2EPC> initial_data();//返回四个通道均为0的初始化数据
    bool set_EPC(const std::vector<Send2EPC> &send_data);//串行设置EPC，每条指令应答核对成功后再发送下一条
private:
    bool send_data(const Send2EPC &single_send_data);//发送一条EPC指令
    bool receive_data(const Send2EPC &expected_data);//接受数据并判断是否设置成功
    int m_serial_fd;//串口文件描述符
};
