#include "communication/rl/CloseRequest.hpp"
#include "construction/OpticalCavity.hpp"

CloseRequest::CloseRequest(std::uint64_t request_id)
    : RLRequest(request_id,RLRequestType::Close)
{
}

void CloseRequest::apply(OpticalCavity &cavity) const
{
    cavity.close_rl(*this);
}
