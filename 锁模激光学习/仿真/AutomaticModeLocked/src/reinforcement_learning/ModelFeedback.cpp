#include "reinforcement_learning/ModelFeedback.hpp"
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;

namespace
{
cv::FileStorage parse(const std::string &text)
{
    return cv::FileStorage(text,cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
}
std::string command(const std::string &name)
{
    cv::FileStorage json("",cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    json << "command" << name;
    return json.releaseAndGetString();
}
}

ModelFeedback::ModelFeedback(const std::string &model_path,const std::string &config_path,const std::string &device,bool deterministic,
                             const std::string &python,const std::string &script)
{
    //使用套接字对及 MSG_NOSIGNAL，保持进程原有的信号处理方式。
    int sockets[2];
    if (socketpair(AF_UNIX,SOCK_STREAM | SOCK_CLOEXEC,0,sockets))
        throw std::runtime_error("[ModelFeedback]无法创建模型通信通道");
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions,sockets[1],STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions,sockets[1],STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions,sockets[0]);
    posix_spawn_file_actions_addclose(&actions,sockets[1]);
    const std::string executable=python.empty() ? OPTICS_RL_PYTHON : python;
    const std::string worker=script.empty() ? OPTICS_POLICY_WORKER : script;
    std::array<std::string,3> args{executable,"-u",worker};
    char *argv[]{args[0].data(),args[1].data(),args[2].data(),nullptr};
    const int status=posix_spawn(&m_pid,executable.c_str(),&actions,nullptr,argv,environ);
    posix_spawn_file_actions_destroy(&actions);
    close(sockets[1]);
    if (status) {close(sockets[0]);m_pid=-1;throw std::runtime_error("[ModelFeedback]启动Python失败："+std::string(strerror(status)));}
    m_input=m_output=sockets[0];
    try
    {
        cv::FileStorage request("",cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
        request << "command" << "load" << "model_path" << model_path << "simulation_config" << config_path << "device" << device << "deterministic" << static_cast<int>(deterministic);
        const auto response=parse(exchange(request.releaseAndGetString()));
        m_model_path=static_cast<std::string>(response["model_path"]);
    }
    catch (...)
    {
        close(m_input);m_input=m_output=-1;
        kill(m_pid,SIGTERM);waitpid(m_pid,nullptr,0);m_pid=-1;
        throw;
    }
}

ModelFeedback::~ModelFeedback()
{
    if (m_input >= 0) {shutdown(m_input,SHUT_RDWR);close(m_input);}
    if (m_pid > 0)
    {
        //关闭通信端后等待子进程读到 EOF 并退出。
        for (int i=0;i<100;++i)
        {
            if (waitpid(m_pid,nullptr,WNOHANG)!=0) return;
            usleep(10000);
        }
        kill(m_pid,SIGTERM);waitpid(m_pid,nullptr,0);
    }
}

std::string ModelFeedback::exchange(const std::string &request)
{
    std::string line=request;
    //OpenCV pretty-prints JSON; the wire protocol is one JSON object per line.
    for (char &c:line) if (c=='\n' || c=='\r') c=' ';
    line+='\n';
    size_t sent=0;
    while (sent<line.size())
    {
        const auto n=send(m_input,line.data()+sent,line.size()-sent,MSG_NOSIGNAL);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw std::runtime_error("[ModelFeedback]模型进程已断开");
        sent+=static_cast<size_t>(n);
    }
    std::string response;
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(60);
    while (response.find('\n')==std::string::npos)
    {
        const auto left=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
        if (left<=0) throw std::runtime_error("[ModelFeedback]模型响应超时");
        pollfd fd{m_output,POLLIN,0};
        const int polled=poll(&fd,1,static_cast<int>(left));
        if (polled<0 && errno==EINTR) continue;
        if (polled<=0) throw std::runtime_error("[ModelFeedback]模型响应超时");
        char buffer[8192];const auto n=read(m_output,buffer,sizeof(buffer));
        if (n<=0) throw std::runtime_error("[ModelFeedback]模型进程已退出");
        response.append(buffer,static_cast<size_t>(n));
    }
    const auto json=parse(response);
    if (static_cast<int>(json["ok"])==0)
        throw std::runtime_error("[ModelFeedback]"+static_cast<std::string>(json["error"]));
    return response;
}

void ModelFeedback::reset(){exchange(command("reset"));}

ModelFeedback::Decision ModelFeedback::infer(const cv::Mat &signal,const std::array<double,4> &phases)
{
    cv::FileStorage request("",cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    request << "command" << "infer" << "phases_deg" << "[";
    for (double p:phases) request << p;
    request << "]" << "signal" << "[";
    for (int i=0;i<signal.cols;++i) request << signal.at<double>(0,i);
    request << "]";
    const auto result=parse(exchange(request.releaseAndGetString()));
    Decision decision{};int channel=0;
    for (const cv::FileNode &value:result["phases_deg"])
    {
        const double p=static_cast<double>(value);
        if (channel>=4 || !std::isfinite(p) || p<0 || p>360) throw std::runtime_error("[ModelFeedback]模型返回无效EPC设置");
        decision.phases[channel++]=p;
    }
    if (channel!=4) throw std::runtime_error("[ModelFeedback]模型必须返回4个通道");
    decision.step=static_cast<int>(result["step"]);
    decision.peak_snr=static_cast<double>(result["peak_snr"]);
    decision.candidate=static_cast<int>(result["pulse_candidate"])!=0;
    decision.done=static_cast<int>(result["done"])!=0;
    return decision;
}
