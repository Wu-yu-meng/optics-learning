#include "WaveformAnalyzer.hpp"
#include <QApplication>
#include <QCommandLineParser>
#include <QFont>

int main(int argc,char *argv[])
{
    //Qt5需要在创建窗口前启用高DPI，保持字体、布局和窗口缓冲区使用同一套坐标。
#if QT_VERSION < QT_VERSION_CHECK(6,0,0)
    QApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QApplication::setAttribute(Qt::AA_UseHighDpiPixmaps);
#endif
#if QT_VERSION >= QT_VERSION_CHECK(5,14,0)
    QApplication::setHighDpiScaleFactorRoundingPolicy(Qt::HighDpiScaleFactorRoundingPolicy::PassThrough);
#endif
    QApplication application(argc,argv);
    application.setApplicationName("WaveformAnalyzer");
    application.setStyle("Fusion");
    application.setFont(QFont("Noto Sans CJK SC",10));
    QCommandLineParser parser;
    parser.setApplicationDescription("离线查看示波器CSV，拖动平移、按钮缩放时间和电压坐标轴。");
    parser.addHelpOption();
    parser.addPositionalArgument("directory","要加载的文件夹，可省略后在界面中选择。","[directory]");
    parser.process(application);
    const QStringList arguments = parser.positionalArguments();
    WaveformAnalyzer window(arguments.isEmpty() ? QString::fromUtf8(ANALYZER_DEFAULT_DIRECTORY) : arguments.first());
    window.show();
    return application.exec();
}
