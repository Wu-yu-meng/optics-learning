#include "communication/rl/StepRequest.hpp"
#include "construction/OpticalCavity.hpp"

StepRequest::StepRequest(std::uint64_t request_id,const std::array<double,4> &phases_deg,size_t rounds)
    : RLRequest(request_id,RLRequestType::Step),phases_deg(phases_deg),rounds(rounds)
{
}

void StepRequest::apply(OpticalCavity &cavity) const
{
    cavity.start_rl_step(*this);
}
