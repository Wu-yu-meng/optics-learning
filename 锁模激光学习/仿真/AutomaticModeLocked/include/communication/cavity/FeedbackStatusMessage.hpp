#pragma once
#include "communication/cavity/CavityMessage.hpp"
#include <string>
class FeedbackStatusMessage : public CavityMessage
{
public:
    FeedbackStatusMessage(int mode,std::string status,bool paused=false):m_mode(mode),m_status(std::move(status)),m_paused(paused){}
    void apply(UIManager &ui) const override;
    int mode() const {return m_mode;}
    const std::string &status() const {return m_status;}
private:
    bool m_paused;
    int m_mode;
    std::string m_status;
};
