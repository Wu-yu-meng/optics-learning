#pragma once
#include "communication/ui/UIMessage.hpp"
#include <string>

//调整光功率仪或示波器的观察范围，ZoomPower对示波器表示缩放电压。
class PowerViewMessage : public UIMessage
{
public:
    enum class Operation {ZoomTime,ZoomPower,Pan,Reset};

    PowerViewMessage(const std::string &instrument_name,Operation operation,double first = 0.0,double second = 0.0);
    void apply(OpticalCavity &cavity) const override;
    bool allowed_during_training() const override { return true; }

private:
    std::string m_instrument_name;
    Operation m_operation;
    double m_first;
    double m_second;
};
