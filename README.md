# BuildingDetector Studio

Программа выделяет здания на аэрофотоснимках. Можно посмотреть маску, выбрать здание, узнать его площадь и периметр, сохранить PNG и JSON.

## Сборка

Windows x64, MSVC с поддержкой C++20, CMake, Qt 6.8+ (Quick, QuickControls2, Concurrent), OpenCV 4 и LibTorch.
Для GPU нужны CUDA-версия LibTorch, совместимые CUDA Toolkit и драйвер NVIDIA. также необходимо прописать под своё устройство CMakePresets.json так как по умолчанию там указанны настройки разработчика проекта (мои)

Запускайте команды в Git Bash из корня проекта. Проверьте пути к библиотекам и генератор Visual Studio в файле пресетов. Каталоги с DLL Qt и OpenCV должны быть в PATH.

### CUDA

```bash
cmake --preset local-cuda
cmake --build --preset local-cuda
```

### CPU

```bash
cmake --preset local-cpu
cmake --build --preset local-cpu
```

Далее приведены команды для CUDA-сборки. Для CPU-сборки замените `build/cuda/Release` на `build/qt/Release`, в bds_predict укажите cpu, в окне отключите GPU. Обучение и оценка выбирают устройство автоматически.

## 1. Графический интерфейс

```bash
./build/cuda/Release/BuildingDetectorStudio.exe
```

Откройте PNG или JPEG, выберите модель и нажмите «Начать анализ». Щелчок по зданию показывает его характеристики. PNG сохраняет выбранный вид, JSON содержит все найденные здания.

## 2. Анализ одного снимка

Веса и снимок нужны отдельно. GUI ищет обе модели по тем же путям, что указаны ниже.

```bash
./build/cuda/Release/bds_predict.exe outputs/mixed_v3_dice/unet_best.pt test.jpg cuda bn tta
./build/cuda/Release/bds_predict.exe models/bds_unet_v1.pt test.jpg cpu no-bn baseline
```

Вторая команда запускает старую модель на CPU из той же CUDA-сборки.
Профили — baseline, overlap, weighted, tta, multiscale, maximum. 
Каждый запуск перезаписывает original.png, mask.png, overlay.png и buildings.json в outputs/predictions/.

## 3. Оценка качества

В data/prepared/ нужны разделы val и test. Для обучения также нужны train и manifest.csv.
В каждом разделе image/ и label/ содержат одноимённые PNG 256×256 вида whu_0000001.png. Снимок цветной, маска одноканальная. Фон обозначен 0, здание — 255.

```bash
./build/cuda/Release/bds_evaluate.exe val 5 tta > demo_val.csv
./build/cuda/Release/bds_evaluate.exe test 5 tta 0.45 clean
```

Число 5 ограничивает каждый источник пятью парами. Для полной выборки укажите 0.
На val сравниваются 9 порогов и 3 режима обработки маски. На test проверяется одна комбинация.

## 4. Обучение

Короткая проверка с остановкой после двух батчей и продолжением до конца первой эпохи.

```bash
./build/cuda/Release/bds_train.exe --smoke --epochs 1 --stop-after 2 --output outputs/demo01
./build/cuda/Release/bds_train.exe --smoke --epochs 1 --resume --output outputs/demo01
```

Для повторной демонстрации выберите новую папку в обеих командах. Полное обучение запускается отдельно.

```bash
./build/cuda/Release/bds_train.exe --adaptive --epochs 40 --batch-size 8 --output outputs/run01
```

Для продолжения добавьте --resume к той же команде.


- src/cli — команды обучения, предсказания и оценки.
- src/ml — U-Net, загрузка данных, аугментации, обучение и метрики.
- src/inference — прогноз по тайлам и объединение результатов.
- src/analysis — обработка маски, контуры, геометрия и экспорт JSON.
- src/gui — запуск Qt, интерфейс QML и контроллер анализа.

## Веса моделей

Скачать обученные модели можно в разделе
[Releases](https://github.com/pologovlev-collab/BuildingDetectorStudio_v2/releases).

Архив BDS_weights.zip необходимо распаковать в корень проекта
с сохранением структуры каталогов.

- models/bds_unet_v1.pt — первая версия U-Net.
- outputs/mixed_v3_dice/unet_best.pt — улучшенная версия U-Net
  с Batch Normalization.
- outputs/mixed_v3_dice/metrics.csv — результаты обучения за 40 эпох.