#pragma once

#include <QObject>
#include <QString>
#include <QUrl>
#include <QFutureWatcher>
#include <QVariantList>
#include <QVariantMap>
#include <QTemporaryDir>
#include <QFuture>
#include "BuildingAnalyzer.h"

class AnalysisController : public QObject {
    Q_OBJECT

    Q_PROPERTY(int modelIndex READ modelIndex WRITE setModelIndex NOTIFY modelChanged)

    Q_PROPERTY(QString weightsPath READ weightsPath NOTIFY modelChanged)

    Q_PROPERTY(bool modelAvailable READ modelAvailable NOTIFY modelChanged)

    Q_PROPERTY(bool busy READ busy NOTIFY stateChanged)

    Q_PROPERTY(QString status READ status NOTIFY stateChanged)

    Q_PROPERTY(int buildingCount READ buildingCount NOTIFY stateChanged)

    Q_PROPERTY(QUrl overlayUrl READ overlayUrl NOTIFY stateChanged)

    Q_PROPERTY(QUrl maskUrl READ maskUrl NOTIFY stateChanged)

    Q_PROPERTY(bool hasResults READ hasResults NOTIFY stateChanged)

    Q_PROPERTY(QVariantMap selectedBuilding READ selectedBuilding NOTIFY selectionChanged)

    Q_PROPERTY(QVariantList selectedPolygon READ selectedPolygon NOTIFY selectionChanged)

private:
    int modelIndex_ = 1;

    bool busy_ = false;
    QString status_ = "Готов к работе";

    cv::Mat original_;
    AnalysisResult result_;

    QUrl overlayUrl_;
    QUrl maskUrl_;
    int resultVersion_ = 0;
    QTemporaryDir temporaryDir_;

    int selectedIndex_ = -1;

    struct JobResult {
        cv::Mat image;
        AnalysisResult analysis;
        QString error;
    };

    QFutureWatcher<JobResult> watcher_;

    static JobResult runAnalysis(QString imagePath, QString weights, bool batchNorm, bool useCuda, AnalysisConfig config);

    void finishAnalysis();
    bool publishImage();
    bool canSave(const QUrl &fileUrl);
    bool useBatchNorm() const { return modelIndex_ == 1; }
    void setModelIndex(int index);

public:
    explicit AnalysisController(QObject *parent = nullptr);
    ~AnalysisController();

    int modelIndex() const { return modelIndex_; }
    bool busy() const { return busy_; }
    QString status() const { return status_; }

    QUrl overlayUrl() const { return overlayUrl_; }
    QUrl maskUrl() const { return maskUrl_; }

    int buildingCount() const { return static_cast<int>(result_.buildings.size()); }

    void setStatus(const QString &text) {
        status_ = text;
        Q_EMIT stateChanged();
    }

    bool hasResults() const { return !overlayUrl_.isEmpty() && !maskUrl_.isEmpty(); }

    QString weightsPath() const;
    bool modelAvailable() const;

    QVariantMap selectedBuilding() const;
    QVariantList selectedPolygon() const;

    Q_INVOKABLE void selectBuilding(double u, double v);
    Q_INVOKABLE void analyze(const QUrl &imageUrl, bool useCuda, int profile, double threshold, double minArea, bool clearMask);
    Q_INVOKABLE void clearResults();
    Q_INVOKABLE void saveImage(const QUrl &fileUrl, int mode);
    Q_INVOKABLE void saveJson(const QUrl &fileUrl);

    Q_SIGNAL void modelChanged();
    Q_SIGNAL void stateChanged();
    Q_SIGNAL void selectionChanged();
};