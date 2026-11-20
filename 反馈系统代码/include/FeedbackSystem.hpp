#pragma once
#include "EPC.hpp"
#include "Oscilloscope.hpp"
#include <random>

struct FeedbackInput
{
    const OscilloscopeData &oscilloscope_data;//本次采集的波形
    const std::vector<Send2EPC> &epc_data;//采集本次波形时已经生效的EPC设置
};


struct FeedbackOutput
{
    bool is_locked;//本次采集是否满足脉冲判据
    std::vector<Send2EPC> epc_data;//下一次需要设置的EPC数据
};

class FeedbackSystem
{
public:
    FeedbackSystem();
    FeedbackOutput feedback(const FeedbackInput &feedback_input);
private:
    bool is_locked(const OscilloscopeData &oscilloscope_data) const;//判断本次采集是否存在有效脉冲
    std::vector<Send2EPC> generate_random_epc_settings(const std::vector<Send2EPC> &epc_data);//生成随机EPC设置

    int m_downsample_factor;//下采样分组点数
    double m_foreground_voltage_ratio;//前景平均幅值需要超过背景中位数的倍数
    double m_min_pulse_peak_voltage_v;//候选脉冲的最低峰值电压，单位V
    std::mt19937_64 m_random_engine;//随机引擎
    
    
};
