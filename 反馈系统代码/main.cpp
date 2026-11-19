#include "Oscilloscope.hpp"
#include "EPC.hpp"
#include "FeedbackSystem.hpp"
#include <chrono>
#include <iostream>
#include <thread>
using namespace std::chrono_literals;

int main()
{

    //初始化
    EPC epc;
    Oscilloscope oscilloscope;
    FeedbackSystem feedback_system;
    std::vector<Send2EPC> send_data = EPC::initial_data();//初始的发送值

    //主循环
    while (true)
    {
        //设置EPC
        while (!epc.set_EPC(send_data))
        {
            std::cout << "[EPC]设置失败，重新设置\n";
        }

        //取流然后处理
        const OscilloscopeData oscilloscope_data = oscilloscope.get_data();

        //将OscilloscopeData和send_data编码为feed_back_input
        const FeedbackInput feed_back_input{oscilloscope_data,send_data};

        //评估计算数据
        const FeedbackOutput feed_back_output = feedback_system.feedback(feed_back_input);

        //将feed_back_output编码为send_data
        std::vector<Send2EPC> send_data_temp = feed_back_output.epc_data;
        send_data = send_data_temp;
    }

    return 0;
}
