#include "communication/ui/SetFeedbackModeMessage.hpp"
#include "construction/OpticalCavity.hpp"
void SetFeedbackModeMessage::apply(OpticalCavity &cavity) const {cavity.set_feedback_mode(m_mode);}
