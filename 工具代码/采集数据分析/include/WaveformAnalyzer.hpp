#pragma once
#include <QString>
#include <QWidget>
#include <cstddef>

class QCheckBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class WaveformPlot;

//离线查看采集记录，不连接实验设备。
class WaveformAnalyzer : public QWidget
{
public:
    explicit WaveformAnalyzer(const QString &directory,QWidget *parent = nullptr);

protected:
    void keyPressEvent(QKeyEvent *event) override;

private:
    void choose_directory();
    void load_directory(const QString &directory);
    void load_file(const QString &path);
    void filter_files();
    void move_file(int direction);
    void update_view();
    void update_cursors();
    void apply_view();
    void export_image();

    QString m_directory;
    WaveformPlot *m_plot;
    QListWidget *m_files;
    QLineEdit *m_filter;
    QLabel *m_directory_label;
    QLabel *m_count_label;
    QLabel *m_file_label;
    QLabel *m_stats_label;
    QLabel *m_cursor_label;
    QLabel *m_status_label;
    QCheckBox *m_recursive;
    QCheckBox *m_keep_view;
    QCheckBox *m_relative_time;
    QDoubleSpinBox *m_time_start;
    QDoubleSpinBox *m_time_span;
    QDoubleSpinBox *m_voltage_min;
    QDoubleSpinBox *m_voltage_span;
    QPlainTextEdit *m_details;
    std::ptrdiff_t m_stats_first = -1;
    std::ptrdiff_t m_stats_end = -1;
};
