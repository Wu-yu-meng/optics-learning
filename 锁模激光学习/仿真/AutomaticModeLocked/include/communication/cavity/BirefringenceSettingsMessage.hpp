#pragma once
#include "communication/cavity/CavityMessage.hpp"
#include <string>

//计算线程返回双折射扰动器实际使用的参数
struct BirefringenceSettingsMessage : public CavityMessage
{
    BirefringenceSettingsMessage(const std::string &element_name,double orientation_deg,double delta_phase_deg);
    void apply(UIManager &ui) const override;

    std::string element_name;//器件的唯一名称
    double orientation_deg;//主轴角度，单位deg
    double delta_phase_deg;//相位差，单位deg
};
