#include "communication/cavity/TrainingStateMessage.hpp"
#include "UI/UIManager.hpp"

TrainingStateMessage::TrainingStateMessage(bool active) : active(active)
{
}

void TrainingStateMessage::apply(UIManager &ui) const
{
    ui.set_training(active);
}
