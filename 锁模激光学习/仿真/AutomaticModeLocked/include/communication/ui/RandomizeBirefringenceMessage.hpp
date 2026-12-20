#pragma once
#include "communication/ui/UIMessage.hpp"
#include <string>

//对指定的双折射扰动器执行一次随机化
class RandomizeBirefringenceMessage : public UIMessage
{
public:
    explicit RandomizeBirefringenceMessage(const std::string &element_name);
    void apply(OpticalCavity &cavity) const override;

private:
    std::string m_element_name;//器件的唯一名称
};
