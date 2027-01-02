import QtQuick
// Curiosity. It goes where your attention goes: the window you're in, its tabs when they turn,
// the place your cursor rests. It knows where things are and that they changed, never what they say.
QtObject {
    id: roam
    property var win: null                            // { x, y, w, h, what }
    property var been: ({}); property int looks: 0; property int step: 0; property real until: 0; property string why: ""
    property real restX: 0; property real restY: 0; property real still: 0; property bool lingering: false; property real over: 0
    readonly property var shapes: ({ terminal: "code", browser: "read", files: "part", editor: "write", talk: "talk", other: "keep" })
    function kindOf(c) { c = c.toLowerCase()
        return /konsole|kitty|alacritty|ghostty|foot|term|wezterm|yakuake/.test(c) ? "terminal" : /chrom|firefox|brave|vivaldi|zen|browser/.test(c) ? "browser" : /dolphin|nautilus|thunar|files/.test(c) ? "files"
            : /code|kate|kwrite|zed|vim|emacs|cursor|office|writer/.test(c) ? "editor" : /discord|telegram|signal|slack|thunderbird/.test(c) ? "talk" : "other" }
    function saw(s) {                                 // "x,y,w,h,program,turned"
        const p = s.split(","); if (p.length < 6 || +p[2] < 60) return; const what = kindOf(p[4]), same = win && win.program === p[4], turned = p[5] === "1"
        const moved = !win || Math.abs(win.x-p[0])+Math.abs(win.y-p[1])+Math.abs(win.w-p[2])+Math.abs(win.h-p[3]) > 40; win = { x: +p[0], y: +p[1], w: +p[2], h: +p[3], program: p[4], what: what }
        been[p[4]] = (been[p[4]] || 0)+1; looks++
        if (turned) { why = "tab"; step = 0; until = 0; being.joy = .5 } else if (!same || moved) { why = "window"; step = 0; until = 0 }
        if (being.mood === "curious" && being.shapeKind !== shapes[what]) being.settle(shapes[what]) }
    function spot() {                                 // where to look next, always beside things, never over them
        const s = being.screenAt(being.px, being.py), there = win && being.screenAt(win.x+win.w/2, win.y+win.h/2), g = there && there.virtualX === s.virtualX && there.virtualY === s.virtualY ? win : { x: s.virtualX, y: s.virtualY, w: s.width, h: s.height }, i = step++, f = (looks*.618+i*.382) % 1
        const top = g.y+14, inX = q => Math.max(g.x+30, Math.min(g.x+g.w-30, q))
        if (why === "tab" && i === 0) hand.did("tab", "I went up to the top of your window, because its title had just changed"); if (why === "window" && i === 0) hand.did("window", "I went to look round the window, because you'd just come to it"); if (why === "tab") return i === 0 ? [inX(being.px), top, .9] : i === 1 ? [inX(g.x+g.w*(.12+.5*f)), top+6, 1.3] : (why = "rest", [g.x+g.w-34, g.y+g.h*.3, 2.4])
        if (why === "window") return i === 0 ? [g.x+34, top+8, 1.2] : i === 1 ? [inX(g.x+g.w*.5), top, 1.1] : i === 2 ? [g.x+g.w-40, top+10, 1.1] : i === 3 ? [g.x+g.w-30, g.y+g.h*(.3+.4*f), 1.8] : (why = "rest", [g.x+g.w-34, g.y+g.h-60, 2])
        if (still > 1.4 && i % 3 !== 2) { hand.did("lean", "I leaned in beside your cursor, because you'd stopped there and I wondered what you'd found"); const left = being.px-s.virtualX > s.width*.5; return [being.px+(left ? -1 : 1)*(1+.33*f)*being.me.distance, being.py+(i % 2 ? 46 : -58), 2.2+1.5*f] }      // you've stopped at something: lean in beside it
        return i % 2 ? [g.x+g.w-34, g.y+g.h*(.15+.7*f), 3+2*f] : [inX(g.x+g.w*f), g.y+g.h-26, 3+2*f] }
    property string on: ""
    function go(dt) {
        const sc = being.screenAt(being.px, being.py), key = sc.virtualX+","+sc.virtualY; if (key !== on) { if (on) hand.did("screen", "I came to this screen, because you crossed to it"); if (on) { until = 0; why = "rest" } on = key }      // you crossed to another screen: it comes too
        still = Math.hypot(being.px-restX, being.py-restY) < 26 ? still+dt : 0; if (!still) { restX = being.px; restY = being.py }
        until -= dt; if (until <= 0) { const p = spot(), s = being.screenAt(p[0], p[1]); being.tx = Math.max(s.virtualX+44, Math.min(s.virtualX+s.width-44, p[0])); being.ty = Math.max(s.virtualY+44, Math.min(s.virtualY+s.height-44, p[1])); until = p[2]/being.me.curiosity }
        // your clicks pass through it unless you rest on it: then it holds still for you
        const near = Math.hypot(being.px-being.x, being.py-being.y) < 46*being.grownBig*being.me.size; over = near ? over+dt : 0; if (near) { being.tx = being.x; being.ty = being.y; until = Math.max(until, .5) }
        lingering = over > .45 }
}
