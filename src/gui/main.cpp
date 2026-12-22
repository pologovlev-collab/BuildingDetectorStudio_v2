#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QVariant>
#include <QQuickStyle>
#include "AnalysisController.h"

int main(int argc, char* argv[]) {
    QGuiApplication app(argc, argv);
    QQuickStyle::setStyle("Basic");

    AnalysisController controller;

    QQmlApplicationEngine engine;

    QVariantMap properties;
    properties["controller"] = QVariant::fromValue(&controller);

    engine.setInitialProperties(properties);
    engine.loadFromModule("BuildingDetector", "Main");
    if (engine.rootObjects().isEmpty()) {
        return -1;
    }
    return app.exec();
}