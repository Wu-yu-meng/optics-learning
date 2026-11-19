#pragma once
#include <vector>

//示波器一次读取到的波形记录
struct OscilloscopeData
{
    std::vector<double> voltage_v;//电压采样队列
    double sample_stride_s;//采样点间隔
    double start_time_s;//采样起始时间
};

class Oscilloscope
{
public:
    Oscilloscope();
    OscilloscopeData get_data();//获取示波器数据
private:
};
