#include "communication/rl/ResetRequest.hpp"
#include "construction/OpticalCavity.hpp"

ResetRequest::ResetRequest(std::uint64_t request_id,std::uint64_t seed,bool randomize_birefringence)
    : RLRequest(request_id,RLRequestType::Reset),seed(seed),randomize_birefringence(randomize_birefringence)
{
}

void ResetRequest::apply(OpticalCavity &cavity) const
{
    cavity.reset_for_rl(*this);
}
