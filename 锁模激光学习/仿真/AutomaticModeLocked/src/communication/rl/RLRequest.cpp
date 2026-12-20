#include "communication/rl/RLRequest.hpp"

RLRequest::RLRequest(std::uint64_t request_id,RLRequestType type)
    : request_id(request_id),type(type)
{
}
