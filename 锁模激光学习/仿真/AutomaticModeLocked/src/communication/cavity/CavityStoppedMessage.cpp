#include "communication/cavity/CavityStoppedMessage.hpp"
#include "UI/UIManager.hpp"

void CavityStoppedMessage::apply(UIManager &ui) const
{
    ui.stop();
}
