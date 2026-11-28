#pragma once
#include "Oscilloscope.hpp"
#include <QFile>
#include <QJsonObject>
#include <QString>
#include <cstddef>

//一段记录对应一个目录，每条波形独立保存
class WaveformRecorder
{
public:
    WaveformRecorder(const QString &root,const QString &address,std::size_t sample_limit);
    void start(const QString &identity,const QString &note);
    void save(const OscilloscopeData &data,std::size_t frame_id);
    void stop(const QString &reason);
    bool recording() const;
    std::size_t count() const;
    const QString& directory() const;

private:
    void write_session();

    QString m_root;
    QString m_address;
    std::size_t m_sample_limit;
    QString m_directory;
    QFile m_index;
    QJsonObject m_session;
    bool m_recording = false;
    std::size_t m_count = 0;
};
