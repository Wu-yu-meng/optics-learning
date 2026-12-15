#include "communication/messages/PowerViewMessage.hpp"
#include "construction/OpticalCavity.hpp"
#include "instrument/TimeTracePlot.hpp"
#include <stdexcept>

PowerViewMessage::PowerViewMessage(const std::string &instrument_name,Operation operation,double first,double second)
    : m_instrument_name(instrument_name),m_operation(operation),m_first(first),m_second(second)
{
}

void PowerViewMessage::apply(OpticalCavity &cavity) const
{
    TimeTracePlot *target = cavity.get_instrument(m_instrument_name).time_plot();
    if (target == nullptr)
    {
        throw std::invalid_argument("[PowerViewMessage]目标仪器没有时域观察窗：" + m_instrument_name);
    }
    TimeTracePlot &plot = *target;
    switch (m_operation)
    {
    case Operation::ZoomTime:
        plot.zoom_time(m_first,m_second);
        break;
    case Operation::ZoomPower:
        plot.zoom_amplitude(m_first,m_second);
        break;
    case Operation::Pan:
        plot.pan_view(m_first,m_second);
        break;
    case Operation::Reset:
        plot.reset_view();
        break;
    }
    cavity.request_observations();
}
