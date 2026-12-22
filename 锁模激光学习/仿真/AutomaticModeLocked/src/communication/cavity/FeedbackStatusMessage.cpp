#include "communication/cavity/FeedbackStatusMessage.hpp"
#include "UI/UIManager.hpp"
void FeedbackStatusMessage::apply(UIManager &ui) const {ui.set_feedback_status(m_mode,m_status,m_paused);}
