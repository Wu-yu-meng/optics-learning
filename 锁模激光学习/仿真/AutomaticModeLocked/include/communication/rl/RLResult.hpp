#pragma once
#include "communication/rl/RLRequest.hpp"
#include "communication/EPCSetting.hpp"
#include "instrument/Photodetector.hpp"
#include <string>
#include <vector>

//只返回不可变的数值快照，奖励和训练终止判据由训练环境计算
struct RLResult
{
    std::uint64_t request_id = 0;
    std::uint64_t episode_id = 0;
    RLRequestType type = RLRequestType::Reset;
    size_t loop_count = 0;
    size_t advanced_rounds = 0;
    std::vector<EPCSetting> epc_settings;
    Photodetector::Measurement measurement{};
    bool success = true;
    std::string error;
};
