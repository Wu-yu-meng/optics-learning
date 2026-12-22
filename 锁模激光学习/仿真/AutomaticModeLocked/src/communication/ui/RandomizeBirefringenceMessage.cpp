#include "communication/ui/RandomizeBirefringenceMessage.hpp"
#include "construction/OpticalCavity.hpp"
#include "optical_element/artificial/RandomBirefringence.hpp"
#include <stdexcept>

RandomizeBirefringenceMessage::RandomizeBirefringenceMessage(const std::string &element_name)
    : m_element_name(element_name)
{
}

void RandomizeBirefringenceMessage::apply(OpticalCavity &cavity) const
{
    RandomBirefringence *birefringence = dynamic_cast<RandomBirefringence *>(&cavity.get_element(m_element_name));
    if (birefringence == nullptr)
    {
        throw std::invalid_argument("[RandomizeBirefringenceMessage]目标器件不是随机双折射扰动器：" + m_element_name);
    }

    birefringence->randomize();
    cavity.reset_feedback_history();
}
