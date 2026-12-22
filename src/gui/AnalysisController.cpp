#include "AnalysisController.h"
#include <QFileInfo>
#include <QtConcurrent/QtConcurrentRun>
#include <opencv2/imgcodecs.hpp>
#include "Predictor.h"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <QPointF>
#include <QImage>

namespace {
    const std::string profileNames[] = {"baseline", "tta", "maximum"};
}

AnalysisController::AnalysisController(QObject *parent)
    : QObject(parent) {
    connect(&watcher_, &QFutureWatcher<JobResult>::finished, this, &AnalysisController::finishAnalysis);
}

void AnalysisController::finishAnalysis( ) {
    JobResult result = watcher_.result();
    if (!result.error.isEmpty()) {
        status_ = "Ошибка: " + result.error;
    }
    else {
        original_ = result.image;
        result_ = result.analysis;
        if (!publishImage()) {
            maskUrl_ = QUrl();
            overlayUrl_ = QUrl();
        }
        else {
            status_ = "Анализ завершен";
        }
    }
    busy_ = false;
    Q_EMIT stateChanged();
}

void AnalysisController::setModelIndex(int index) {
    if (index != modelIndex_ && busy_ == false && (index == 1 || index == 0)) {
        modelIndex_ = index;
        clearResults();
        Q_EMIT modelChanged();
    }
}

QString AnalysisController::weightsPath() const {
    return modelIndex_ == 1 ? "outputs/mixed_v3_dice/unet_best.pt" : "models/bds_unet_v1.pt";
}

bool AnalysisController::modelAvailable() const {
    return QFileInfo(weightsPath()).isFile();
}

void AnalysisController::clearResults() {
    if (busy_) {
        return;
    }
    original_.release();
    result_ = AnalysisResult();
    overlayUrl_ = QUrl();
    maskUrl_ = QUrl();
    selectedIndex_ = -1;
    Q_EMIT selectionChanged();
    setStatus("Готов к работе");
}

AnalysisController::JobResult AnalysisController::runAnalysis(QString imagePath, QString weights, bool batchNorm, bool useCuda, AnalysisConfig config) {
    JobResult result;
    try {
        cv::Mat image = cv::imread(imagePath.toStdString(), cv::IMREAD_COLOR);
        if (image.empty()) {
            throw std::runtime_error("Ошибка: Не удалось загрузить изображение");
        }
        Predictor predictor(weights.toStdString(), useCuda, batchNorm);
        result.analysis = analyzeImage(predictor, image, config);
        result.image = image;
    }
    catch (const std::exception &e) {
        result.error = QString::fromUtf8(e.what());
    }
    return result;
}

void AnalysisController::analyze(const QUrl &imageUrl, bool useCuda, int profile, double threshold, double minArea, bool clearMask) {
    if (busy_) {
        return;
    }

    QString imagePath = imageUrl.toLocalFile();
    if (imagePath.isEmpty())
        return setStatus("Ошибка: Путь к изображению пуст");

    if (!modelAvailable())
        return setStatus("Ошибка: Модель недоступна");

    if (profile < 0 || profile > 2)
        return setStatus("Ошибка: Неизвестный профиль");

    QString weights = weightsPath();
    bool batchNorm = useBatchNorm();

    AnalysisConfig config;
    config.threshold = threshold;
    config.minArea = minArea;
    config.inference = makeProfile(profileNames[profile]);
    if (clearMask)
        config.maskMode = profile == 2 ? MaskMode::Component : MaskMode::Clean;
    clearResults();
    busy_ = true;
    setStatus("Анализ изображения...");

    QFuture<JobResult> future = QtConcurrent::run(&AnalysisController::runAnalysis, imagePath, weights, batchNorm, useCuda, config);
    watcher_.setFuture(future);
}

AnalysisController::~AnalysisController() {
    watcher_.waitForFinished();
}

bool AnalysisController::publishImage() {
    if (original_.empty() || result_.overlay.empty() || result_.mask.empty()) {
        status_ = "Ошибка: Нет данных для публикации";
        return false;
    }
    if (!temporaryDir_.isValid()) {
        status_ = "Не удалось создать временную папку";
        return false;
    }
    resultVersion_++;

    QString overlayName = QString("overlay_%1.png").arg(resultVersion_);
    QString maskName = QString("mask_%1.png").arg(resultVersion_);

    QString overlayPath = temporaryDir_.filePath(overlayName);
    QString maskPath = temporaryDir_.filePath(maskName);
    try {
        bool overlayWritten = cv::imwrite(overlayPath.toStdString(), result_.overlay);
        bool maskWritten = cv::imwrite(maskPath.toStdString(), result_.mask);
        if (!overlayWritten || !maskWritten) {
            throw std::runtime_error("Ошибка при сохранении изображений");
        }
    }
    catch (const std::exception &e) {
        status_ = QString("Ошибка при сохранении изображений: %1").arg(e.what());
        return false;
    }

    overlayUrl_ = QUrl::fromLocalFile(overlayPath);
    maskUrl_ = QUrl::fromLocalFile(maskPath);
    return true;
}

void AnalysisController::selectBuilding(double u, double v) {
    selectedIndex_ = -1;
    if (result_.buildings.empty() || original_.empty() || u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0 || busy_ || !hasResults()) {
        Q_EMIT selectionChanged();
        return;
    }

    cv::Point2f point(static_cast<float>(u * original_.cols), static_cast<float>(v * original_.rows));
    for (size_t i = 0; i < result_.buildings.size(); ++i) {
        const BuildingCandidate &building = result_.buildings[i];
        if (cv::pointPolygonTest(building.polygon, point, false) >= 0) {
            selectedIndex_ = static_cast<int>(i);
            break;
        }
    }
    Q_EMIT selectionChanged();
}

QVariantMap AnalysisController::selectedBuilding() const {
    QVariantMap map;
    if (selectedIndex_ >= 0 && selectedIndex_ < result_.buildings.size()) {
        const BuildingCandidate &building = result_.buildings[selectedIndex_];
        map["id"] = building.id;
        map["area"] = building.area;
        map["perimeter"] = building.perimeter;
        map["compactness"] = building.compactness;
        map["solidity"] = building.solidity;
        map["aspectRatio"] = building.aspectRatio;
        map["center_x"] = building.center.x;
        map["center_y"] = building.center.y;
    }
    return map;
}

QVariantList AnalysisController::selectedPolygon() const {
    QVariantList list;
    if (selectedIndex_ >= 0 && selectedIndex_ < result_.buildings.size()) {
        const BuildingCandidate &building = result_.buildings[selectedIndex_];
        for (const cv::Point &point : building.polygon) {
            list.append(QPointF(double(point.x) / original_.cols, double(point.y) / original_.rows));
        }
    }
    return list;
}

bool AnalysisController::canSave(const QUrl &fileUrl) {
    if (busy_)
        setStatus("Дождитесь завершения анализа");
    else if (!hasResults())
        setStatus("Нет результатов для сохранения");
    else if (!fileUrl.isValid() || !fileUrl.isLocalFile() || fileUrl.toLocalFile().isEmpty())
        setStatus("Неверный путь сохранения");
    else
        return true;

    return false;
}

void AnalysisController::saveImage(const QUrl &fileUrl, int mode) {
    if (!canSave(fileUrl))
        return;
    if (mode < 0 || mode > 2)
        return setStatus("Неизвестный режим сохранения");

    const cv::Mat images[] = {
        original_,
        result_.overlay,
        result_.mask};

    const cv::Mat &image = images[mode];

    QImage::Format format = image.channels() == 1 ? QImage::Format_Grayscale8 : QImage::Format_BGR888;
    QImage qimage(image.data, image.cols, image.rows, image.step, format);
    bool saved = qimage.save(fileUrl.toLocalFile(), "PNG");
    setStatus(saved ? "Изображение успешно сохранено" : "Ошибка: Не удалось сохранить изображение");
}

void AnalysisController::saveJson(const QUrl &fileUrl) {
    if (!canSave(fileUrl))
        return;
    try {
        exportBuildingsJson(result_.buildings, original_.size(), fileUrl.toLocalFile().toStdString());
        setStatus("JSON успешно сохранен");
    }
    catch (const std::exception &e) {
        setStatus(QString::fromUtf8(e.what()));
    }
}