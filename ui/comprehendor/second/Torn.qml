import QtQuick
// A piece that's been torn off. It holds itself up.
Column {
    id: self; property var win; property int index_; required property int pid; required property string txt; required property string kind; required property real gx; required property real gy; required property int scr; required property bool torn
    visible: being.mood === "typing" && self.torn && scr === index_; spacing: 6
    x: gx-win.modelData.virtualX; y: gy-win.modelData.virtualY; width: kind === "code" || kind === "paper" ? 560 : kind === "reckon" ? 260 : 400
    Rectangle { width: parent.width; height: 20; radius: 8; color: "#c0121513"; border.width: 1; border.color: "#40ff8fac"
        Row { anchors.centerIn: parent; spacing: 6; Repeater { model: 5; Rectangle { width: 4; height: 4; radius: 2; color: "#ff8fac" } } }
        MouseArea { objectName: "grip"; anchors.fill: parent; cursorShape: Qt.OpenHandCursor; property point from; preventStealing: true
            onPressed: e => { from = Qt.point(e.x, e.y); table.step() }
            onPositionChanged: e => { const i = table.at(self.pid); table.bits.setProperty(i, "gx", self.gx+e.x-from.x); table.bits.setProperty(i, "gy", self.gy+e.y-from.y) }
            onReleased: being.settleTorn(self.pid) } }
    Piece { width: parent.width; pid: self.pid; txt: self.txt; kind: self.kind; torn: true; most: 420 }
    Tools { width: parent.width; pid: self.pid; torn: true; visible: table.held === self.pid }
}
