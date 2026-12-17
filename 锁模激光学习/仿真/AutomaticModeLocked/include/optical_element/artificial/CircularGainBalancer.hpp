#pragma once
#include "optical_element/OpticalElement.hpp"

//人工器件：根据单周期光场的圆周能量重心施加不对称增益，保持总能量
class CircularGainBalancer : public OpticalElement
{
public:
    CircularGainBalancer(double strength,bool enabled);
    OpticalOutputs propagate(const OpticalInputs &input_optical_fields) override;

private:
    double m_strength;//无量纲调节强度，正值抑制重心所在方向，0表示直通
    bool m_enabled;//是否启用人工均衡
    Eigen::ArrayXcd m_unit_circle;//一个采样窗口对应完整圆周，网格不变时复用
};
