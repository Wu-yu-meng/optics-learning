#include "communication/messages/BirefringenceSettingsMessage.hpp"
#include "UI/UIManager.hpp"

BirefringenceSettingsMessage::BirefringenceSettingsMessage(const std::string &element_name,double orientation_deg,double delta_phase_deg)
    : element_name(element_name),orientation_deg(orientation_deg),delta_phase_deg(delta_phase_deg)
{
}

void BirefringenceSettingsMessage::apply(UIManager &ui) const
{
    ui.set_birefringence_settings(element_name,orientation_deg,delta_phase_deg);
}
