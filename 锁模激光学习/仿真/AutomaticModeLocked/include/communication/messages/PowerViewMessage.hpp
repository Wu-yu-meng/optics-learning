#pragma once
#include "communication/UIMessage.hpp"
#include <string>

//只调整光功率仪的观察范围，不修改光场和计算参数。
class PowerViewMessage : public UIMessage
{
public:
    enum class Operation {ZoomTime,ZoomPower,Pan,Reset};

    PowerViewMessage(const std::string &instrument_name,Operation operation,double first = 0.0,double second = 0.0);
    void apply(OpticalCavity &cavity) const override;

private:
    std::string m_instrument_name;
    Operation m_operation;
    double m_first;
    double m_second;
};
