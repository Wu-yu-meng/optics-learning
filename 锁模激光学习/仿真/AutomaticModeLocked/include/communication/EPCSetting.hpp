#pragma once
#include <string>

//单个EPC通道的实际设置，供UI、随机搜索和强化学习共用
struct EPCSetting
{
    std::string element_name;
    int channel;
    double phase_deg;

    bool operator==(const EPCSetting&) const = default;
};
