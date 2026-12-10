#pragma once
#include <Eigen/Core>
#include <QJsonObject>
#include <QString>
#include <memory>

//一条CSV对应一条独立记录，保留文件中的时间和电压。
struct WaveformData
{
    QString file_path;
    Eigen::VectorXd time_s;
    Eigen::VectorXd voltage_v;
    double sample_stride_s = 0.0;//时间列中相邻采样间隔的中位数。
    double min_sample_stride_s = 0.0;
    QJsonObject metadata;//同名JSON，可缺省。
    QJsonObject session;//同目录中的采集信息，可缺省。

    static bool is_waveform_csv(const QString &path);//区分波形与index.csv等表格。
    static std::shared_ptr<const WaveformData> load(const QString &path);
};
