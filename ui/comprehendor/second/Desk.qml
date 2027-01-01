import QtQuick
import QtQuick.Shapes
// The place to type, and what hangs from it. It starts as one bare line.
Column {
    id: desk
    property var win; property real room: 600
    readonly property bool open: being.mood === "typing"
    readonly property var now: being.now
    readonly property string kind: table.mode || (now.kind || "talk")
    readonly property bool roomy: ["code","read","paper"].indexOf(kind) >= 0 || (front.visible && ["code","read","paper","write"].indexOf(front.kind) >= 0)
    width: !open ? 300 : roomy ? 720 : 400+240*table.grown.comfort
    spacing: 9
    Behavior on width { NumberAnimation { duration: 500; easing.type: Easing.OutCubic } }
    onWidthChanged: being.deskWide = width

    Rectangle { id: box; objectName: "box"; width: parent.width; height: Math.min(240, line.implicitHeight)+26
        gradient: Gradient { orientation: Gradient.Horizontal; GradientStop { position: 0; color: being.tint(0) } GradientStop { position: .5; color: being.tint(1) } GradientStop { position: 1; color: being.tint(2) } }
        radius: !desk.open ? 24 : desk.kind === "code" ? 4 : desk.kind === "read" || desk.kind === "paper" ? 2 : desk.kind === "reckon" ? 12 : 24
        border.color: table.held >= 0 ? "#ff8fac" : Qt.rgba(1, .56, .67, .35+.65*(now.sure || 0)); border.width: 1+1.4*(now.sure || 0)
        Behavior on radius { NumberAnimation { duration: 400 } }
        Flickable { id: fl; x: 18; y: 13; width: parent.width-36-(live.visible ? live.width+12 : 0); height: parent.height-26; contentHeight: line.implicitHeight; clip: true; boundsBehavior: Flickable.StopAtBounds
            TextEdit { id: line; objectName: "line"; width: fl.width; wrapMode: TextEdit.Wrap; textFormat: TextEdit.PlainText; color: "#f4eee2"; selectByMouse: true; selectionColor: "#ff8fac"; selectedTextColor: "#121513"
                font.family: desk.kind === "code" ? "monospace" : "Noto Serif CJK JP"; font.pixelSize: 18
                cursorDelegate: Rectangle { width: 2; color: "#ff8fac"; visible: line.activeFocus && Math.floor(being.t*1.8) % 2 === 0 }
                onActiveFocusChanged: if (activeFocus && !desk.open) being.openDesk()
                onTextChanged: { being.beat(text.length); being.typed(text) }
                onCursorRectangleChanged: { if (cursorRectangle.y < fl.contentY) fl.contentY = cursorRectangle.y; else if (cursorRectangle.y+cursorRectangle.height > fl.contentY+fl.height) fl.contentY = cursorRectangle.y+cursorRectangle.height-fl.height }
                Keys.onPressed: e => {
                    if ((e.key === Qt.Key_Return || e.key === Qt.Key_Enter) && !(e.modifiers & Qt.ShiftModifier)) { e.accepted = true; const w = text; if (w.trim()) { text = ""; table.send(w) } }
                    else if (e.key === Qt.Key_Escape) { e.accepted = true; table.away() }
                    else if (e.key === Qt.Key_Up && text === "" && table.lastSent) { e.accepted = true; text = table.lastSent; cursorPosition = length }
                    else if (e.key === Qt.Key_Z && (e.modifiers & Qt.ControlModifier) && text === "" && table.past) { e.accepted = true; table.undo() } }
                Text { visible: line.text === ""; color: "#8cf4eee2"; font.family: "Noto Serif CJK JP"; font.pixelSize: 18
                    text: !desk.open ? "or type to me here" : table.held >= 0 ? "what should I do with this piece?" : table.mode ? "as "+(table.after.label && table.mode === table.lastKind ? table.after.label : desk.name(table.mode)) : table.grown.hint ? "try: "+table.grown.hint : "" } } }
        MouseArea { anchors.fill: parent; enabled: !desk.open; visible: enabled; cursorShape: Qt.IBeamCursor; onPressed: { being.wanted = true; being.openDesk(); line.forceActiveFocus() } }
        Text { id: live; visible: (now.live || "") !== ""; anchors.right: parent.right; anchors.rightMargin: 18; anchors.verticalCenter: parent.verticalCenter; text: "= "+now.live; color: "#ff8fac"; font.family: "Noto Serif CJK JP"; font.pixelSize: 22 } }
    function name(k) { for (const h of table.grown.handles) if (h[0] === k) return h[1]; return k }

    Text { visible: desk.open && table.note !== ""; width: parent.width; text: table.note; wrapMode: Text.Wrap; color: "#f4eee2"; style: Text.Outline; styleColor: "#121513"; font.family: "Noto Serif CJK JP"; font.pixelSize: 15; horizontalAlignment: Text.AlignHCenter }
    // the ways you've used, waiting while the line is empty
    Flow { width: parent.width; spacing: 6; visible: desk.open && line.text === "" && table.held < 0
        Word { text: being.hearing ? "listening" : "speak"; lit: being.hearing; quiet: true; onTouched: being.talkToggle() }
        Repeater { model: desk.open ? table.grown.handles : []
            Word { required property var modelData; text: modelData[1]; lit: table.mode === modelData[0]; onTouched: { if (table.grown.taught.indexOf(modelData[0]) >= 0) { line.text = modelData[0]+" "; line.cursorPosition = line.length } else table.mode = table.mode === modelData[0] ? "" : modelData[0]; line.forceActiveFocus() } } }
        Word { visible: table.past > 0 && table.bits.count === 0; text: "undo"; quiet: true; onTouched: table.undo() } }
    // tabs: pull one hard enough and it tears off
    Row { spacing: 4; visible: desk.open && table.tabs > 0
        Repeater { model: table.bits
            Rectangle { id: tab; required property int pid; required property string txt; required property bool torn; required property string kind
                visible: !torn || pull.pressed; opacity: torn ? 0 : 1; width: torn ? 0 : Math.min(150, Math.max(46, (desk.width-4*table.tabs)/Math.max(1, table.tabs))); height: 24; radius: 6; color: table.front === pid ? "#f2121513" : "#b0121513"; border.width: 1; border.color: table.front === pid ? "#80ff8fac" : "#30f4eee2"
                Text { x: 8; width: parent.width-14; anchors.verticalCenter: parent.verticalCenter; elide: Text.ElideRight; text: tab.txt.split("\n")[0]; color: "#f4eee2"; font.family: "Noto Serif CJK JP"; font.pixelSize: 12 }
                Shape { visible: pull.pressed && !tab.torn && pull.far > 8; ShapePath { strokeColor: "#ff8fac"; strokeWidth: Math.max(.6, 4-pull.far/28); fillColor: "transparent"; startX: tab.width/2; startY: 12; PathLine { x: pull.mouseX; y: pull.mouseY } } }
                MouseArea { id: pull; objectName: "tab"; anchors.fill: parent; cursorShape: Qt.OpenHandCursor; preventStealing: true; property real far: 0; property point from
                    onPressed: e => { from = Qt.point(e.x, e.y); far = 0; table.front = tab.pid }
                    onPositionChanged: e => { far = Math.hypot(e.x-from.x, e.y-from.y); const g = mapToItem(null, e.x, e.y), gx = g.x+desk.win.modelData.virtualX-40, gy = g.y+desk.win.modelData.virtualY-10
                        if (!tab.torn && far > 90) { table.step(); table.tear(tab.pid, gx, gy, desk.win.modelData) } else if (tab.torn) { const i = table.at(tab.pid); table.bits.setProperty(i, "gx", gx); table.bits.setProperty(i, "gy", gy) } }
                    onReleased: { if (tab.torn) being.settleTorn(tab.pid) } } } } }
    Piece { id: front; objectName: "front"; width: parent.width; readonly property var b: { table.tabs; table.front; return table.get(table.front) }
        visible: desk.open && table.tabs > 0 && b !== null; pid: visible ? b.pid : -1; txt: visible ? b.txt : ""; kind: visible ? b.kind : "talk"; most: Math.max(90, desk.room-box.height-230) }
    Tools { width: parent.width; pid: front.pid; visible: front.visible }
    // grown the second time you use a way; until it's sure, the other things you might have meant
    Flow { width: parent.width; spacing: 6; visible: front.visible && !table.waiting && table.held < 0 && line.text === ""
        Repeater { model: table.after.tools; Word { required property string modelData; text: modelData; onTouched: modelData === "open its petals" ? hand.petals(front.txt+" "+table.lastSent+" kgirl") : mind.say(modelData === "what did I keep" ? modelData : modelData+(table.lastKind === "write" || table.lastKind === "read" ? ", please" : ""), table.lastKind) } }
        Text { visible: table.after.others.length > 0; height: 28; verticalAlignment: Text.AlignVCenter; text: "I took that as "+table.after.label+". Or was it"; color: "#f4eee2"; style: Text.Outline; styleColor: "#121513"; font.family: "Noto Serif CJK JP"; font.pixelSize: 14 }
        Repeater { model: table.after.others; Word { required property var modelData; text: modelData[1]; quiet: true; onTouched: table.retry(modelData[0]) } } }
}
