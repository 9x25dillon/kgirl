import QtQuick
// Something it offers: a word you can touch.
Rectangle {
    id: w
    property string text: ""; property bool lit: false; property bool quiet: false
    signal touched()
    width: t.implicitWidth+20; height: 28; radius: 14
    color: lit ? "#ff8fac" : m.containsMouse ? "#3a2f33" : "#e61b1f1c"; border.width: 1; border.color: lit ? "#ff8fac" : quiet ? "#40f4eee2" : "#80ff8fac"
    Text { id: t; anchors.centerIn: parent; text: w.text; color: w.lit ? "#121513" : "#f4eee2"; font.family: "Noto Serif CJK JP"; font.pixelSize: 14 }
    MouseArea { id: m; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: w.touched() }
    NumberAnimation on opacity { from: 0; to: 1; duration: 700 }
    NumberAnimation on scale { from: .7; to: 1; duration: 450; easing.type: Easing.OutBack }
}
