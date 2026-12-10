#include "communication/messages/PowerViewMessage.hpp"
#include "construction/OpticalCavity.hpp"
#include "instrument/VirtualOpticalPowerVisualizer.hpp"

PowerViewMessage::PowerViewMessage(const std::string &instrument_name,Operation operation,double first,double second)
    : m_instrument_name(instrument_name),m_operation(operation),m_first(first),m_second(second)
{
}

void PowerViewMessage::apply(OpticalCavity &cavity) const
{
    VirtualOpticalPowerVisualizer &instrument = dynamic_cast<VirtualOpticalPowerVisualizer &>(cavity.get_instrument(m_instrument_name));
    switch (m_operation)
    {
    case Operation::ZoomTime:
        instrument.zoom_time(m_first,m_second);
        break;
    case Operation::ZoomPower:
        instrument.zoom_power(m_first,m_second);
        break;
    case Operation::Pan:
        instrument.pan_view(m_first,m_second);
        break;
    case Operation::Reset:
        instrument.reset_view();
        break;
    }
    cavity.request_observations();
}
