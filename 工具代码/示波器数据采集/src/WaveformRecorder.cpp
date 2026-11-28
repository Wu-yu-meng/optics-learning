#include "WaveformRecorder.hpp"
#include <QDateTime>
#include <QDir>
#include <QJsonDocument>
#include <QSaveFile>
#include <QUuid>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace
{
void save_json(const QString &path,const QJsonObject &object)
{
    QSaveFile file(path);
    const QByteArray bytes = QJsonDocument(object).toJson(QJsonDocument::Indented);
    if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit())
    {
        throw std::runtime_error("采集信息保存失败：" + path.toStdString());
    }
}
}

WaveformRecorder::WaveformRecorder(const QString &root,const QString &address,std::size_t sample_limit)
    : m_root(root),m_address(address),m_sample_limit(sample_limit)
{
}

void WaveformRecorder::start(const QString &identity,const QString &note)
{
    if (m_recording)
    {
        return;
    }
    const QString name = QDateTime::currentDateTimeUtc().toString("yyyyMMdd_HHmmss_zzz") + "_" +
        QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    m_directory = QDir(m_root).absoluteFilePath(name);
    if (!QDir().mkpath(m_directory))
    {
        throw std::runtime_error("无法创建记录目录：" + m_directory.toStdString());
    }
    m_count = 0;
    m_session = {
        {"format_version",1},
        {"started_utc",QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)},
        {"device_identity",identity},
        {"address",m_address},
        {"source","CH1"},
        {"protocol","VXI-11"},
        {"requested_sample_limit",static_cast<double>(m_sample_limit)},
        {"data_start_index",1},
        {"transfer_encoding","SRIBINARY"},
        {"bytes_per_sample",2},
        {"requested_trigger_mode","AUTO"},
        {"stop_after","SEQUENCE"},
        {"time_unit","s"},
        {"voltage_unit","V"},
        {"time_formula","time_s = start_time_s + sample_index * sample_stride_s; sample_index starts at 0"},
        {"voltage_formula","voltage_v = (adc_code - yoff) * ymult + yzero"},
        {"timestamp_meaning","Host request/receive timestamps, not oscilloscope hardware trigger timestamps"},
        {"recording_mode","Separate single acquisitions; gaps between records are not sampled"},
        {"note",note},
        {"waveform_count",0},
        {"state","recording"},
    };
    write_session();
    m_index.setFileName(QDir(m_directory).filePath("index.csv"));
    if (!m_index.open(QIODevice::WriteOnly | QIODevice::NewOnly))
    {
        throw std::runtime_error("无法创建记录索引");
    }
    const QByteArray header = "record_index,frame_id,capture_started_unix_ns,capture_completed_unix_ns,"
        "sample_count,sample_stride_s,start_time_s,capture_duration_ms,waveform_file,metadata_file\n";
    if (m_index.write(header) != header.size() || !m_index.flush())
    {
        throw std::runtime_error("无法写入记录索引");
    }
    m_recording = true;
}

void WaveformRecorder::save(const OscilloscopeData &data,std::size_t frame_id)
{
    const QString stem = QString("waveform_%1").arg(static_cast<qulonglong>(m_count + 1),6,10,QChar('0'));
    const QString csv_name = stem + ".csv";
    const QString json_name = stem + ".json";
    const QString csv_path = QDir(m_directory).filePath(csv_name);
    const QString temporary_path = csv_path + ".tmp";

    //保存全部传回的采样点，17位有效数字用于保留double精度
    std::ofstream csv(temporary_path.toStdString(),std::ios::out | std::ios::trunc);
    csv.imbue(std::locale::classic());
    csv << std::setprecision(17);
    csv << "time_s,voltage_v,adc_code\n";
    for (Eigen::Index index = 0; index < data.voltage_v.size(); ++index)
    {
        csv << data.start_time_s + static_cast<double>(index) * data.sample_stride_s << ','
            << data.voltage_v(index) << ',' << data.raw_samples(index) << '\n';
    }
    csv.close();
    if (!csv || !QFile::rename(temporary_path,csv_path))
    {
        throw std::runtime_error("波形CSV保存失败：" + csv_path.toStdString());
    }

    QJsonObject settings;
    for (const auto &entry : data.settings)
    {
        settings.insert(QString::fromStdString(entry.first),QString::fromStdString(entry.second));
    }
    const QJsonObject metadata = {
        {"record_index",static_cast<double>(m_count + 1)},
        {"frame_id",static_cast<double>(frame_id)},
        {"waveform_file",csv_name},
        //纳秒时间戳用十进制字符串保存，避免JSON数值的精度损失
        {"capture_started_unix_ns",QString::number(data.capture_started_unix_ns)},
        {"capture_completed_unix_ns",QString::number(data.capture_completed_unix_ns)},
        {"capture_started_utc",QDateTime::fromMSecsSinceEpoch(
            data.capture_started_unix_ns / 1000000,Qt::UTC).toString(Qt::ISODateWithMs)},
        {"sample_count",static_cast<double>(data.voltage_v.size())},
        {"sample_stride_s",data.sample_stride_s},
        {"start_time_s",data.start_time_s},
        {"end_time_s",data.start_time_s + static_cast<double>(data.voltage_v.size() - 1) * data.sample_stride_s},
        {"capture_duration_ms",data.capture_duration_ms},
        {"voltage_min_v",data.voltage_v.minCoeff()},
        {"voltage_max_v",data.voltage_v.maxCoeff()},
        {"ymult",data.ymult},
        {"yzero",data.yzero},
        {"yoff",data.yoff},
        {"scope_settings",settings},
    };
    save_json(QDir(m_directory).filePath(json_name),metadata);

    const QByteArray row = (QString::number(m_count + 1) + ',' + QString::number(frame_id) + ',' +
        QString::number(data.capture_started_unix_ns) + ',' + QString::number(data.capture_completed_unix_ns) + ',' +
        QString::number(data.voltage_v.size()) + ',' + QString::number(data.sample_stride_s,'g',17) + ',' +
        QString::number(data.start_time_s,'g',17) + ',' + QString::number(data.capture_duration_ms,'g',17) + ',' +
        csv_name + ',' + json_name + '\n').toUtf8();
    if (m_index.write(row) != row.size() || !m_index.flush())
    {
        throw std::runtime_error("记录索引写入失败");
    }
    ++m_count;
    m_session.insert("waveform_count",static_cast<double>(m_count));
    write_session();
}

void WaveformRecorder::stop(const QString &reason)
{
    if (!m_recording)
    {
        return;
    }
    m_recording = false;
    m_index.close();
    m_session.insert("ended_utc",QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    m_session.insert("state","stopped");
    m_session.insert("stop_reason",reason);
    m_session.insert("waveform_count",static_cast<double>(m_count));
    write_session();
}

bool WaveformRecorder::recording() const
{
    return m_recording;
}

std::size_t WaveformRecorder::count() const
{
    return m_count;
}

const QString& WaveformRecorder::directory() const
{
    return m_directory;
}

void WaveformRecorder::write_session()
{
    save_json(QDir(m_directory).filePath("session.json"),m_session);
}
