#pragma once
#include "communication/cavity/CavityMessage.hpp"

//通知UI训练已经接管或释放器件参数控制
struct TrainingStateMessage : public CavityMessage
{
    explicit TrainingStateMessage(bool active);
    void apply(UIManager &ui) const override;

    bool active;
};
