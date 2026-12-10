#pragma once
#include "WaveformData.hpp"
#include <QPointF>
#include <QRectF>
#include <QWidget>
#include <array>
#include <utility>

class QTimer;
class QPainter;

//只读CSV波形的绘图区，所有交互都在UI线程中完成。
class WaveformPlot : public QWidget
{
    Q_OBJECT
public:
    struct View
    {
        double time_start_s = 0.0;//相对于记录起点。
        double time_span_s = 1.0;
        double voltage_min_v = -1.0;
        double voltage_span_v = 2.0;
    };

    struct Cursors
    {
        bool time_enabled = false;
        bool voltage_enabled = false;
        std::array<double,2> time_s{};//T1、T2，相对于记录起点。
        std::array<double,2> voltage_v{};//V1、V2，实际电压。
    };

    explicit WaveformPlot(QWidget *parent = nullptr);
    QSize minimumSizeHint() const override;
    void set_data(std::shared_ptr<const WaveformData> data,bool keep_view);
    const std::shared_ptr<const WaveformData>& data() const;
    const View& view() const;
    void set_view(const View &view);
    void set_relative_time(bool relative);
    void zoom_time(double factor);
    void zoom_voltage(double factor);
    void auto_size();//当前时间范围的纵轴AUTO，仅调整一次。
    void reset_view();
    const Cursors& cursors() const;
    void enable_time_cursors(bool enabled);
    void enable_voltage_cursors(bool enabled);
    void center_cursors();//把四条游标放回当前观察窗内。
    std::pair<Eigen::Index,Eigen::Index> visible_indices() const;//首点包含、末点不包含。

signals:
    void view_changed();
    void cursors_changed();

protected:
    void paintEvent(QPaintEvent *) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    enum class CursorTarget { None, T1, T2, V1, V2 };
    QRectF plot_rect() const;
    CursorTarget cursor_at(const QPointF &position) const;
    void update_pointer(const QPointF &position);
    void draw_cursors(QPainter &painter,const QRectF &plot) const;
    void notify_cursors();
    void constrain_time();
    void notify_view();

    std::shared_ptr<const WaveformData> m_data;
    View m_view;
    Cursors m_cursors;
    bool m_relative_time = true;
    bool m_dragging = false;
    CursorTarget m_dragged_cursor = CursorTarget::None;
    QPointF m_previous_mouse;
    QTimer *m_view_timer;//拖动只保留最新范围，最多约每16ms更新一次画面和统计。
};
