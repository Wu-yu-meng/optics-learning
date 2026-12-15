#include "instrument/Instrument.hpp"

Instrument::~Instrument() = default;

TimeTracePlot *Instrument::time_plot()
{
    return nullptr;
}
