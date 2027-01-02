import QtQuick
// The string that runs through code. Each letter is lit in turn and moves the way its line behaves.
Item {
    id: all
    property var t; property var view; property bool mono: true; property real clock: 0; property real end: 0
    property bool playing: false; property bool shown: false; property var what: null; property var letters: []
    signal finished(var data)
    readonly property var long: ({ still: .3, spin: 1.5, whirl: 2.1, breathe: 1.6, rise: 1.2, sway: 1.2 })
    function stop() { playing = false; shown = false; letters = []; what = null }
    function play(d, rest) {
        stop(); const txt = t.text; if (!txt) return
        if (d.ok === false && d.at >= 0) { const r = t.positionToRectangle(d.at); if (r.y < view.contentY || r.y+r.height > view.contentY+view.height) view.contentY = Math.max(0, Math.min(view.contentHeight-view.height, r.y-view.height/2)) }
        else if (!rest) view.contentY = 0
        const top = view.contentY, a = t.positionAt(0, top+1), b = t.positionAt(t.width+50, top+view.height-1); let how = new Array(Math.max(0, b-a+1)).fill("hop")
        for (const m of d.moves) for (let i = Math.max(a, m[0]); i < Math.min(b+1, m[1]); i++) how[i-a] = m[2]
        let o = [], bad = -1
        for (let i = a; i <= b && i < txt.length; i++) { const c = txt[i]; if (c.trim() === "") continue; const r = t.positionToRectangle(i); if (d.ok === false && d.at >= 0 && bad < 0 && i >= d.at) bad = o.length
            o.push({ c: c, x: r.x, y: r.y, h: r.height, how: how[i-a], after: d.slap && i >= d.slap[0], s: 0, g: 1e9 }) }
        if (!o.length) { finished(d); return }
        if (d.ok === false && bad < 0) bad = d.at < 0 ? 0 : o.length-1
        const dt = Math.max(.0035, Math.min(.05, 2.8/o.length)), wait = d.slap ? .55 : 0; let last = 0
        o.forEach((l, i) => { l.s = d.ran ? -9 : d.ok === false && i > bad ? 1e9 : wait+i*dt; if (d.ok === false) { l.g = (d.ran ? 0 : wait+bad*dt+.35)+Math.abs(i-bad)*dt*.8; last = Math.max(last, l.g+.6) } else last = Math.max(last, l.s+(long[l.how] || .9)+.9) })
        what = d; letters = o; end = last; clock = rest ? last : 0; shown = true; playing = !rest }
    FrameAnimation { running: all.playing; onTriggered: { all.clock += Math.min(.05, frameTime); if (all.clock >= all.end) { all.playing = false; const d = all.what; if (d.ok !== false) { all.shown = false; all.letters = [] } all.finished(d) } } }
    Repeater { model: all.letters
        Text { id: l; required property var modelData; required property int index
            readonly property real long: all.long[modelData.how] || .9
            readonly property real q: Math.max(0, Math.min(3, all.clock-modelData.s)); readonly property real p: Math.min(1, q/long)          // through its own movement
            readonly property real g: Math.max(0, Math.min(1, (all.clock-modelData.g)/.5)); readonly property string how: modelData.how; readonly property real arc: Math.sin(Math.PI*p)
            readonly property real fell: modelData.after && all.what && all.what.slap ? Math.pow(Math.max(0, 1-all.clock/.42), 2)*all.what.slap[1] : 0
            readonly property real out: 1-p
            text: modelData.c; font: all.t.font; transformOrigin: Item.Center
            x: modelData.x+(q > 0 && p < 1 ? how === "slide" ? -34*out*out : how === "pull" ? -16*arc : how === "shiver" ? 2.6*Math.sin(p*46)*out : 0 : 0)
            y: modelData.y+fell+2*g+(q > 0 && p < 1 ? how === "rise" ? -24*arc : how === "drop" ? -20*out*Math.abs(Math.cos(p*7)) : how === "hop" ? -9*arc : how === "fall" ? 15*arc : 0 : 0)
            rotation: q <= 0 || p >= 1 ? 0 : how === "spin" ? 720*p : how === "whirl" ? 1800*Math.pow(p, 2.4) : how === "sway" ? 26*Math.sin(p*10)*out : how === "fall" ? 80*arc : 0
            scale: q <= 0 || p >= 1 ? 1 : how === "swell" ? 1+.55*arc : how === "breathe" ? 1+.22*Math.sin(p*12)*out : 1
            opacity: q > 0 && p < 1 ? how === "rise" ? 1-.55*arc : how === "slide" ? .3+.7*p : 1 : 1
            transform: [ Rotation { origin.x: l.width/2; origin.y: l.height/2; axis { x: 1; y: 0; z: 0 } angle: l.how === "flip" && l.p < 1 ? -360*l.p*l.p*(3-2*l.p) : 0 },
                         Scale { origin.x: l.width/2; xScale: l.how === "open" && l.q > 0 ? Math.max(.05, Math.min(1, l.p*1.6)) : 1 } ]
            readonly property color done: "#f4eee2"; readonly property color ash: "#6b6f6b"
            readonly property real lit: q <= 0 ? 0 : q < long+.2 ? 1 : Math.max(0, 1-(q-long-.2)/.7)
            readonly property color light: lit > 0 ? Qt.hsva((index*.014+q*.45) % 1, .72, 1, 1) : done
            readonly property color base: all.what && all.what.ran ? done : q <= 0 ? "#9a9c94" : done
            readonly property color now: lit > 0 ? Qt.rgba(base.r+(light.r-base.r)*lit, base.g+(light.g-base.g)*lit, base.b+(light.b-base.b)*lit, 1) : base
            color: g > 0 ? Qt.rgba(now.r+(ash.r-now.r)*g, now.g+(ash.g-now.g)*g, now.b+(ash.b-now.b)*g, 1) : now } }
}
