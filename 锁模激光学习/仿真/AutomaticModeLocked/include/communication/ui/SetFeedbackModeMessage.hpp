#pragma once
#include "communication/ui/UIMessage.hpp"
class SetFeedbackModeMessage : public UIMessage
{
public:
    explicit SetFeedbackModeMessage(int mode):m_mode(mode){}
    void apply(OpticalCavity &cavity) const override;
private:
    int m_mode;
};
