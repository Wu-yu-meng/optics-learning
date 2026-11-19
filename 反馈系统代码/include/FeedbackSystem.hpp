#pragma once
#include "EPC.hpp"
#include "Oscilloscope.hpp"

struct FeedbackInput
{
    const OscilloscopeData &oscilloscope_data;//本次采集的波形
    const std::vector<Send2EPC> &epc_data;//采集本次波形时已经生效的EPC设置
};


struct FeedbackOutput
{
    bool is_locked;//是否锁模
    std::vector<Send2EPC> epc_data;//下一次需要设置的EPC数据
};

class FeedbackSystem
{
public:
    FeedbackSystem();
    FeedbackOutput feedback(const FeedbackInput &feedback_input);
private:
    bool is_locked(const OscilloscopeData &oscilloscope_data) const;//判断是否锁模
    
    
};
