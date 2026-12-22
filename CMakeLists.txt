cmake_minimum_required(VERSION 3.20)
project(BuildingDetectorStudio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Torch REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgcodecs imgproc )
find_package(Qt6 6.8 REQUIRED COMPONENTS Quick QuickControls2 Concurrent )

add_library(bds_core STATIC
    src/ml/UNet.cpp
    src/ml/BuildingDataset.cpp
    src/ml/Metrics.cpp
    src/analysis/BuildingExporter.cpp
    src/inference/Predictor.cpp
    src/analysis/BuildingAnalyzer.cpp
    src/ml/Augmentation.cpp
    src/ml/Trainer.cpp
    src/analysis/MaskPostprocessor.cpp
)

target_include_directories(bds_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ml"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/inference"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/analysis"
    ${TORCH_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(bds_core PUBLIC 
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)

if(TORCH_CXX_FLAGS)
    separate_arguments(TORCH_COMPILE_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}" )
    target_compile_options(bds_core PUBLIC ${TORCH_COMPILE_FLAGS})
endif()

target_compile_options(bds_core PUBLIC
    /external:anglebrackets
    /external:W0
    /wd4267
    /utf-8
)

file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
function(bds_copy_torch_dlls target)
    add_custom_command(
        TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS} $<TARGET_FILE_DIR:${target}>
        VERBATIM
    )
endfunction()

function(add_bds_program name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE bds_core)
    bds_copy_torch_dlls(${name})
endfunction()

add_bds_program(bds_predict src/cli/predict.cpp)
add_bds_program(bds_evaluate src/cli/evaluate.cpp)
add_bds_program(bds_train src/cli/train.cpp)


qt_standard_project_setup(REQUIRES 6.8)
qt_add_executable(BuildingDetectorStudio
    src/gui/main.cpp
    src/gui/AnalysisController.h
    src/gui/AnalysisController.cpp
)
set_source_files_properties(
    src/gui/Main.qml
    PROPERTIES QT_RESOURCE_ALIAS Main.qml
)
qt_add_qml_module(BuildingDetectorStudio
    URI BuildingDetector
    QML_FILES src/gui/Main.qml
)
target_link_libraries(BuildingDetectorStudio PRIVATE
    Qt6::Quick
    Qt6::QuickControls2
    Qt6::Concurrent
    bds_core
)
target_compile_definitions(
    BuildingDetectorStudio PRIVATE QT_NO_KEYWORDS
)
bds_copy_torch_dlls(BuildingDetectorStudio)
