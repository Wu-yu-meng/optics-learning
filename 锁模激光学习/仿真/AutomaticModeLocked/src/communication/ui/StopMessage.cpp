#include "communication/ui/StopMessage.hpp"
#include "construction/OpticalCavity.hpp"

void StopMessage::apply(OpticalCavity &cavity) const
{
    cavity.stop();
}
