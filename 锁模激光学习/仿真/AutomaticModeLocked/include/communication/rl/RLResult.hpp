#pragma once
#include "communication/rl/RLRequest.hpp"
#include "communication/EPCSetting.hpp"
#include "instrument/Photodetector.hpp"
#include <string>
#include <vector>

//只返回不可变的数值快照，奖励和训练终止判据由训练环境计算
struct RLBirefringenceSetting
{
    std::string element_name;
    double orientation_deg=0.0,delta_phase_deg=0.0;
};

struct RLResult
{
    std::uint64_t request_id = 0;
    std::uint64_t episode_id = 0;
    RLRequestType type = RLRequestType::Reset;
    size_t loop_count = 0;
    size_t advanced_rounds = 0;
    double optical_energy_pj=0.0,optical_peak_w=0.0,optical_concentration=0.0;
    std::vector<EPCSetting> epc_settings;
    std::vector<RLBirefringenceSetting> birefringence_settings;//评估记录实际扰动，策略观测不使用这些隐藏参数
    double spectral_kurtosis=0.0;//输出端双偏振光功率谱的 Pearson 峰度，仅供仿真训练打分。
    Photodetector::Measurement measurement{};
    bool success = true;
    std::string error;
};
