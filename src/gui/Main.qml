pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts
ApplicationWindow {
    id: window
    required property var controller

    readonly property color backgroundColor: "#0D1117"
    readonly property color panelColor: "#161B22"
    readonly property color accentColor: "#2563EB"
    readonly property color textColor: "#F0F6FC"

    readonly property int sidebarWidth: 340
    readonly property int panelPadding: 18
    readonly property int elementSpacing: 10
    readonly property int titleFontSize: 20
    readonly property int labelFontSize: 14
    readonly property int secondaryFontSize: 13
    readonly property int cornerRadius: 8
    readonly property int buttonHeight: 44
    readonly property bool resultReady: window.controller.hasResults
    readonly property bool resultsAvailable: resultReady && !window.controller.busy

    component HeaderButton: Button {
        id: control

        Layout.preferredHeight: 32
        leftPadding: 12
        rightPadding: 12
        opacity: enabled ? 1 : 0.45

        background: Rectangle {
            color: window.accentColor
            radius: window.cornerRadius
        }

        contentItem: Text {
            text: control.text
            color: "white"
            font.pixelSize: window.labelFontSize
            font.bold: true
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }

    component PanelText:Text{
        color:window.textColor
        font.pixelSize:window.labelFontSize
        font.bold:true
    }

    onResultReadyChanged: {
        overlaySelector.currentIndex = resultReady ? 1 : 0
    }

    width:1200
    height:800
    visible:true
    title: "BuildingDetector Studio"
    color:window.backgroundColor
    header: ToolBar{
        background:Rectangle{
            color:window.backgroundColor
        }
        height: 48

        RowLayout{
            anchors.leftMargin:window.panelPadding
            anchors.rightMargin:window.panelPadding
            anchors.fill:parent
            anchors.topMargin: 8
            anchors.bottomMargin: 8
            spacing:window.elementSpacing
            Text{
                text:"BuildingDetector Studio"
                color: window.textColor
                font.pixelSize: window.titleFontSize
            }
            Item{
                Layout.fillWidth:true
            }

            HeaderButton {
                text: "Открыть"
                enabled: !window.controller.busy
                onClicked: picker.open()
            }

            HeaderButton {
                text: "Закрыть"
                enabled: !window.controller.busy

                onClicked: {
                    photo.source = ""
                    window.controller.clearResults()
                }
            }

            HeaderButton {
                text: "Сохранить PNG"
                enabled: window.resultsAvailable

                onClicked: saveImageDialog.open()
            }

            HeaderButton {
                text: "Сохранить JSON"
                enabled: window.resultsAvailable

                onClicked: saveJsonDialog.open()
            }
        }

    }
    RowLayout{
        anchors.fill:parent
        
            Rectangle{
                id:rec
                radius:window.cornerRadius
                Layout.fillHeight:true
                Layout.preferredWidth: window.sidebarWidth
                color:window.panelColor
                Column{
                    anchors.top:parent.top
                    anchors.left:parent.left
                    anchors.right:parent.right
                    anchors.margins:window.panelPadding
                    spacing:window.elementSpacing
                    enabled: !window.controller.busy
                    PanelText{
                        text:"Параметры анализа"
                    }
                    PanelText{
                        text:"Модель"
                    }
                    ComboBox{
                        id:modelSelector
                        width: parent.width
                        model:[
                            "U-Net V1 - базовая",
                            "U-Net V3 - улучшенная"
                        ]
                        currentIndex:window.controller.modelIndex
                        onActivated:(index)=> {
                            window.controller.modelIndex = index
                        }

                    }

                    ComboBox{
                        id:profileSelector
                        width: parent.width
                        model:[
                            "Быстрый",
                            "Точный - TTA",
                            "Максимальный - TTA + Multiscale"
                        ]
                        currentIndex: 1
                        onActivated: (index) => {
                            thresholdSlider.value = index === 2 ? 0.35 : 0.45
                        }

                    }
                    PanelText{
                        text: "Порог вероятности: " + thresholdSlider.value.toFixed(2)
                    }
                    Slider{
                        id:thresholdSlider
                        width: parent.width
                        from:0.05
                        to:0.95
                        stepSize:0.05
                        value:0.45
                        snapMode: Slider.SnapAlways
                    }
                    PanelText{
                        text: "Минимальная площадь: " + Math.round(minAreaSlider.value) + " px²"
                    }
                    Slider{
                        id:minAreaSlider
                        width: parent.width
                        from:0
                        to:1000
                        stepSize:5
                        value:20
                        snapMode: Slider.SnapAlways
                    }

                    CheckBox {
                        id: gpuSelector
                        text: "Использовать GPU (CUDA)"
                        palette.windowText: window.textColor
                        font.pixelSize:window.labelFontSize
                        checked: true
                    }

                    CheckBox {
                        id:clearMaskSelector
                        text: "Очистить маску от шумов"
                        font.pixelSize:window.labelFontSize
                        palette.windowText: window.textColor
                        checked: true
                    }

                    Button{
                        text:window.controller.busy?"Анализ...":"Начать анализ"
                        enabled: photo.status === Image.Ready && window.controller.modelAvailable
                        width: parent.width
                        height: window.buttonHeight
                        onClicked: {
                            window.controller.analyze(
                            photo.source,
                            gpuSelector.checked,
                            profileSelector.currentIndex,
                            thresholdSlider.value,
                            minAreaSlider.value,
                            clearMaskSelector.checked);
                        }
                    }

                    PanelText{
                        text:"найдено зданий: "+window.controller.buildingCount
                    }
                    Column{
                        id: details
                        property var building: window.controller.selectedBuilding
                        visible: building.id!==undefined
                        spacing:window.elementSpacing
                        PanelText{
                            text:"Выбрано здание: "+details.building.id
                        }
                        PanelText{
                            text:"Площадь: "+Math.round(details.building.area||0)+" px²"
                        }
                        PanelText{
                            text:"Периметр: "+Math.round(details.building.perimeter||0)+" px"
                        }
                        PanelText{
                            text:"компактность: "+Number(details.building.compactness??0).toFixed(2)
                        }
                        PanelText{
                            text:"Заполнение выпуклой оболочки: "+Number(details.building.solidity??0).toFixed(2)
                        }
                        PanelText{
                            text:"Соотношение сторон: "+Number(details.building.aspectRatio??0).toFixed(2)
                        }
                    }

                    
                }

            }
        Rectangle{
            id:workspace
            Layout.fillHeight:true
            Layout.fillWidth:true
            radius:window.cornerRadius
            clip:true
            color:window.panelColor

            FileDialog{
                id:picker

                title:"Выбрать изображение"
                nameFilters:["картинки (*.png *.jpg *.jpeg)"]

                onAccepted:{
                    window.controller.clearResults()
                    overlaySelector.currentIndex = 0
                    photo.source=selectedFile
                }
            }

            FileDialog{
                id:saveImageDialog

                title:"Сохранить изображение"
                fileMode:FileDialog.SaveFile
                defaultSuffix:"png"
                nameFilters:["PNG (*.png)"]

                onAccepted:{
                    window.controller.saveImage(selectedFile,overlaySelector.currentIndex)
                }
            }
            FileDialog{
                id:saveJsonDialog

                title:"Экспортировать здания в Json"
                fileMode:FileDialog.SaveFile
                defaultSuffix:"json"
                nameFilters:["Json (*.json)"]

                onAccepted:{
                    window.controller.saveJson(selectedFile)
                }
            }

            Item {
                id: viewer
                anchors.fill: parent
                clip: true
                readonly property real fitScale:
                    photo.sourceSize.width > 0 && photo.sourceSize.height > 0
                    ? Math.min(width / photo.sourceSize.width,height / photo.sourceSize.height): 1.0

                ComboBox{
                    id:overlaySelector
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: window.panelPadding
                    model:[
                        "Оригинал",
                        "Результат",
                        "Маска"
                    ]
                    currentIndex: 0
                    z: 2

                    enabled: window.resultsAvailable
                }

                Image {
                    id: photo
                    source: ""
                    asynchronous: true
                    fillMode: Image.PreserveAspectFit

                    anchors.centerIn: parent
                    width: sourceSize.width * viewer.fitScale 
                    height: sourceSize.height * viewer.fitScale 

                    Image {
                        id: overlay
                        anchors.fill: parent
                        cache: false
                        asynchronous: true
                        source: {
                            if (!window.controller.hasResults) return ""
                            if (overlaySelector.currentIndex === 1)
                                return window.controller.overlayUrl
                            if (overlaySelector.currentIndex === 2)
                                return window.controller.maskUrl
                            return ""
                        }
                    }

                    Canvas{
                        id:canvas
                        anchors.fill: parent
                        visible: window.resultsAvailable
                        property var points: window.controller.selectedPolygon

                        onPointsChanged: requestPaint()
                        onWidthChanged: requestPaint()
                        onHeightChanged: requestPaint()

                        onPaint: {
                            const ctx = getContext("2d")
                            ctx.clearRect(0, 0, width, height)
                            ctx.lineWidth = 3
                            ctx.strokeStyle = "#22D3EE"
                            if (points.length < 3)
                                return

                            ctx.beginPath()
                            ctx.moveTo(points[0].x * width, points[0].y * height)

                            for (let i = 1; i < points.length; ++i) {
                                ctx.lineTo(points[i].x * width, points[i].y * height)
                            }

                            ctx.closePath()
                            ctx.stroke()
                        }
                    }

                    MouseArea{
                        anchors.fill: parent
                        enabled: window.resultsAvailable
                        onClicked:(mouse)=>{
                            window.controller.selectBuilding(mouse.x / width,mouse.y / height)
                        }
                    }
                }

            }

            Button{
                anchors.centerIn:parent
                visible:photo.status===Image.Null
    
                text:"Выбрать Изображение"
                implicitWidth:220
                implicitHeight:48

                background:Rectangle{
                    radius:window.cornerRadius
                    color:window.panelColor
                }
                onClicked:picker.open()
            }
            Text{
                anchors.centerIn:parent
                visible:photo.status===Image.Loading
                text:"Загрузка изображения"
                color: "#F5F7FB"
            }
            Text {
                anchors.centerIn: parent
                visible: photo.status === Image.Error

                text: "Не удалось загрузить изображение"
                color: "#F87171"
            }
        }
    }

    footer:ToolBar{

        height:window.buttonHeight
        background:Rectangle{
            color:window.panelColor
        }

        RowLayout{
            anchors.fill: parent
            anchors.leftMargin:window.panelPadding
            anchors.rightMargin:window.panelPadding

            Label{
                text: window.controller.status
                color:window.textColor
                font.pixelSize:window.labelFontSize
                Layout.fillWidth:true
                elide:Text.ElideRight
            }
            Label{
                
                text: photo.status === Image.Ready? photo.sourceSize.width + " × " +photo.sourceSize.height : ""
                color:window.textColor
                font.pixelSize:window.secondaryFontSize
                Layout.alignment: Qt.AlignRight | Qt.AlignVCenter
                elide:Text.ElideRight
            }
        }

    }
}