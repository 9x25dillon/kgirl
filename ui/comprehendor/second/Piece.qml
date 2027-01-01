import QtQuick
import QtQuick.Shapes
// A piece of paper: an answer, a page, or something cut from one.
Rectangle {
    id: p
    property int pid; property string txt; property string kind; property bool torn: false
    property real most: 420                           // the tallest it may be before it scrolls
    readonly property bool held: table.held === pid
    readonly property bool cutting: table.scissors
    readonly property string sum: kind === "reckon" ? hand.reckon(txt) : ""
    readonly property bool mono: kind === "code"
    readonly property int count: rows().length
    radius: mono ? 5 : kind === "paper" || kind === "read" ? 3 : 14
    border.width: held ? 2 : 1; border.color: held ? "#ff8fac" : "#50f4eee2"
    height: view.height+(sum ? big.height : 0)+30+outbox.height
    gradient: Gradient { GradientStop { position: 0; color: being.tint(0) } GradientStop { position: .55; color: being.tint(1) } GradientStop { position: 1; color: being.tint(2) } }

    function rows() {                                  // every line as it's drawn: where it starts, where it ends
        let o = [], at = 0, g = 0; const L = t.length
        while (at <= L && g++ < 6000) { const r = t.positionToRectangle(at), end0 = t.positionAt(t.width+50, r.y+r.height/2); let n = Math.max(at, end0)
            while (n < L && t.positionToRectangle(n).y <= r.y+1) n++
            const last = n >= L && t.positionToRectangle(L).y <= r.y+1
            o.push([at, last ? L : n, r.y, r.height]); if (last || n <= at) break; at = n }
        return o }
    function snip(pts) {
        if (pts.length < 2) return; let len = 0, x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9
        for (let i = 0; i < pts.length; i++) { const q = pts[i]; x0 = Math.min(x0,q.x); x1 = Math.max(x1,q.x); y0 = Math.min(y0,q.y); y1 = Math.max(y1,q.y); if (i) len += Math.hypot(q.x-pts[i-1].x, q.y-pts[i-1].y) }
        const a = pts[0], b = pts[pts.length-1], far = Math.hypot(b.x-a.x, b.y-a.y), R = rows()
        if (len < 14) return
        if (far/len > .84) {                          // a straight line: in half
            if (Math.abs(b.x-a.x) > Math.abs(b.y-a.y) && kind !== "reckon") { const y = (a.y+b.y)/2; let best = null
                for (let i = 1; i < R.length; i++) if (!best || Math.abs(R[i][2]-y) < Math.abs(best[2]-y)) best = R[i]
                if (best) table.halve(pid, hand.halves(txt, best[0], kind === "code" ? "code" : "line")); else table.tell("There's only one line here. Cut it downwards.") }
            else { const x = (a.x+b.x)/2; table.halve(pid, hand.columns(txt, JSON.stringify(R.map(r => [r[0], Math.min(r[1], t.positionAt(x, r[2]+r[3]/2)), r[1]])), kind)) } }
        else {                                        // drawn round something: take it out
            const S = R.filter(r => Math.min(y1, r[2]+r[3])-Math.max(y0, r[2]) > r[3]*.4).map(r => [t.positionAt(x0, r[2]+r[3]/2), Math.min(r[1], t.positionAt(x1, r[2]+r[3]/2))])
            table.lift(pid, hand.lift(txt, JSON.stringify(S), kind)) } }

    Flickable { id: view; x: 16; y: 15+outbox.height; width: parent.width-32; height: Math.min(p.most, t.implicitHeight); contentHeight: t.implicitHeight; clip: true; interactive: !p.cutting && contentHeight > height
        boundsBehavior: Flickable.StopAtBounds
        TextEdit { id: t; width: view.width; text: p.txt; readOnly: true; selectByMouse: false; wrapMode: p.mono ? TextEdit.WrapAnywhere : TextEdit.Wrap; textFormat: TextEdit.PlainText
            color: letters.shown ? "transparent" : "#f4eee2"; selectionColor: "#ff8fac"; selectedTextColor: "#121513"; font.family: p.mono ? "monospace" : "Noto Serif CJK JP"; font.pixelSize: p.kind === "reckon" ? 24 : p.mono ? 14 : 16
            Keys.onEscapePressed: table.away()
            // a click holds the piece, a drag chooses words, two clicks choose one
            MouseArea { anchors.fill: parent; enabled: !p.cutting; cursorShape: Qt.IBeamCursor; preventStealing: true; property int from: 0; property point down; property bool drew: false
                onPressed: e => { t.forceActiveFocus(); drew = false; down = Qt.point(e.x, e.y); from = t.positionAt(e.x, e.y) }
                onPositionChanged: e => { if (drew || Math.hypot(e.x-down.x, e.y-down.y) > 6) { drew = true; t.select(from, t.positionAt(e.x, e.y)) } }
                onClicked: if (!drew) { t.deselect(); table.hold(p.pid) }
                onDoubleClicked: e => { t.cursorPosition = t.positionAt(e.x, e.y); t.selectWord(); drew = true } } }
        Letters { id: letters; t: t; view: view; onFinished: d => table.lit(p.pid, d) }
    }
    function spot(i) { const r = t.positionToRectangle(i); return mapToItem(null, view.x+r.x+4, view.y+Math.max(0, Math.min(view.height, r.y-view.contentY+r.height/2))) }
    onVisibleChanged: if (visible) table.views[pid] = p
    onTxtChanged: letters.stop()
    onPidChanged: { table.views[pid] = p; letters.stop(); Qt.callLater(() => { if (typeof settle === "function") settle() }) }
    Component.onCompleted: { table.views[pid] = p; Qt.callLater(settle) }
    function settle() { showOut(false); if (mono && table.broken(pid)) { const d = Object.assign({}, table.readings[pid]); d.resting = true; letters.play(d, true) } }
    Connections { target: table; function onShine(pid, d) { if (pid === p.pid && p.visible) { if (d.ok !== false) being.ache = 0; letters.play(d, false) } } function onLookedChanged() { if (typeof p.showOut === "function") p.showOut(true) } }
    // what it said when it ran: the words rise from the line that made them
    property var risen: []; property real up: 9
    function showOut(rise) { const r = table.outs[pid], s = r ? r.out.map(o => o[1]).join("").replace(/\n+$/, "") : ""; if (s === said.text) return; said.text = s; risen = []; if (!s || !rise) { up = 9; return }
        let o = [], k = 0; for (const seg of r.out) for (const c of seg[1]) { if (k >= s.length || o.length > 500) break; if (c.trim()) { const q = said.positionToRectangle(k); let at = 0; for (let i = 1; i < seg[0]; i++) at = txt.indexOf("\n", at)+1
            const f = t.positionToRectangle(seg[0] ? at : 0); if (q.y < outview.height) o.push({ c: c, x: q.x, y: q.y, fx: f.x+20+(k*37 % 90), fy: outbox.height+f.y-view.contentY, s: o.length*.012 }) } k++ }
        risen = o; up = 0 }
    Item { id: outbox; visible: said.text !== ""; x: 16; y: 12; width: parent.width-32; height: said.text ? outview.height+14 : 0
        Flickable { id: outview; width: parent.width; height: Math.min(150, said.implicitHeight); contentHeight: said.implicitHeight; clip: p.up >= 9; interactive: contentHeight > height; boundsBehavior: Flickable.StopAtBounds
            TextEdit { id: said; width: outview.width; readOnly: true; selectByMouse: true; wrapMode: TextEdit.Wrap; textFormat: TextEdit.PlainText; color: p.risen.length ? "transparent" : "#ffd3de"; font.family: "monospace"; font.pixelSize: 14; selectionColor: "#ff8fac"; selectedTextColor: "#121513" } }
        Rectangle { visible: said.text !== ""; y: parent.height-7; width: parent.width; height: 1; color: "#40ff8fac" }
        FrameAnimation { running: p.risen.length > 0; onTriggered: { p.up += Math.min(.05, frameTime); if (p.up > p.risen.length*.012+1.3) { p.risen = []; p.up = 9 } } }
        Repeater { model: p.risen; Text { required property var modelData; required property int index; readonly property real e: Math.max(0, Math.min(1, (p.up-modelData.s)/1.2)); readonly property real k: 1-Math.pow(1-e, 3)
            text: modelData.c; font: said.font; color: Qt.hsva((index*.014+e*.5) % 1, .7*(1-e*.8), 1, 1); opacity: e <= 0 ? 0 : .25+.75*e; x: modelData.fx+(modelData.x-modelData.fx)*k+Math.sin(e*9+index)*7*(1-e); y: modelData.fy+(modelData.y-modelData.fy)*k; scale: 1.7-.7*k } } }
    Rectangle { visible: view.contentHeight > view.height+1; x: parent.width-8; width: 3; radius: 2; color: "#80ff8fac"; y: view.y+view.contentY/view.contentHeight*view.height; height: Math.max(20, view.height*view.height/view.contentHeight) }
    Text { id: big; visible: p.sum !== ""; anchors.right: parent.right; anchors.rightMargin: 18; anchors.bottom: parent.bottom; anchors.bottomMargin: 10; text: "= "+p.sum; color: "#ff8fac"; font.family: "Noto Serif CJK JP"; font.pixelSize: 30 }
    // the blade may start a little outside the paper, like real scissors
    MouseArea { id: blade; objectName: "blade"; x: -14; y: -8; width: parent.width+28; height: parent.height+14; z: 5; enabled: p.cutting; visible: enabled; cursorShape: Qt.CrossCursor; property var pts: []; preventStealing: true
        onPressed: e => pts = [Qt.point(e.x, e.y)]
        onPositionChanged: e => pts = pts.concat([Qt.point(e.x, e.y)])
        onReleased: { const q = pts.map(k => Qt.point(k.x-14-view.x, k.y-8-view.y+view.contentY)); pts = []; p.snip(q) }
        onWheel: e => view.contentY = Math.max(0, Math.min(view.contentHeight-view.height, view.contentY-e.angleDelta.y/2))
        Shape { visible: blade.pts.length > 1; ShapePath { strokeColor: "#ff8fac"; strokeWidth: 2; strokeStyle: ShapePath.DashLine; dashPattern: [4,3]; fillColor: "transparent"; PathPolyline { path: blade.pts } } } }
}
