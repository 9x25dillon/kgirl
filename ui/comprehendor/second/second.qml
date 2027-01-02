import QtQuick 6.12
import QtQuick.Window 6.12
import QtQuick.Shapes 6.12
import QtQuick.Effects 6.12
import org.kde.layershell 1.0 as Shell

// The being itself: one line that becomes every shape it takes, how it moves, and what it does next.
QtObject {
    id: being
    // ---- the part of itself it may rewrite: see myself.py ----
    property QtObject me: QtObject { property real speed: 1; property real size: 1; property real hue: .957; property real colour: 1; property real light: .78; property real thickness: 1; property real wobble: 1; property real stretch: 1
        property real points: 5; property real pointed: 0; property real tilt: 0; property real distance: 120; property real curiosity: 1; property real picture: 1 }
    property var toBe: ({}); property real typedAt: -9
    property var self_: Timer { interval: 120; repeat: true; running: being.mood !== "unborn"; triggeredOnStart: true
        onTriggered: { const d = new Date(), h = d.getHours(); being.toBe = JSON.parse(hand.become(JSON.stringify({ typing: being.mood === "typing" && being.t-being.typedAt < 2, open: being.mood === "typing", roaming: being.mood === "curious", hearing: being.mood === "listening" || being.hearing,
            thinking: being.busy || table.waiting, happy: being.joy > 0, hurt: being.ache > .5, night: h >= 21 || h < 7, fed: being.fed, steady: being.steady, pace: being.pace, far: Math.min(1, Math.hypot(being.tx-being.x, being.ty-being.y)/900), time: being.t, hour: h }))) } }
    function becoming(dt) { const f = 1-Math.exp(-dt/.35); for (const k in toBe) { let d = toBe[k]-me[k]; if (k === "hue") d = ((d+1.5) % 1)-.5; if (Math.abs(d) > 1e-4) me[k] = k === "hue" ? (me[k]+d*f+1) % 1 : me[k]+d*f } }
    readonly property bool small: mood === "still" || mood === "shadowing"
    property real asCursor: small ? 1 : 0; Behavior on asCursor { NumberAnimation { duration: 1800 } }
    property real asGrey: ache > .5 && mood === "typing" ? 1 : 0; Behavior on asGrey { NumberAnimation { duration: 1800 } }
    function blend(a, b, f) { return Qt.rgba(a.r+(b.r-a.r)*f, a.g+(b.g-a.g)*f, a.b+(b.b-a.b)*f, 1) }
    readonly property color ink: Qt.hsla(me.hue, me.colour, me.light, 1)
    readonly property int n: 260
    property string mood: "unborn"
    property real since: 0
    property real t: 0
    property real px: -1; property real py: -1        // you
    property real bornX: -1; property real bornY: -1
    property real x: 0; property real y: 0            // it
    property real vx: 0; property real vy: 0
    property real tx: 0; property real ty: 0
    property real mix: 1                              // how far one shape has become the next
    property var from: []; property var to: []; property var line: []
    property real presence: 0
    property real blank: 0                            // the empty prompt over the face
    property string said: ""
    property string wants: ""
    property string under: ""
    property string yours: ""                         // your words, filling the empty face
    property bool busy: false
    property var now: ({ kind: "", label: "", sure: 0, live: "" })       // what it thinks you're typing
    property bool hearing: false                      // the microphone, while the desk is open
    property real deskWide: 400
    property var desk_: Table { id: table }
    property real size: 1
    readonly property var backgroundList: backgrounds
    property int backgroundOffset: 0
    property real backgroundClock: 0
    readonly property int backgroundIndex: backgroundList.length ? (Math.floor(trait(31, 0, backgroundList.length)) + backgroundOffset) % backgroundList.length : -1
    readonly property url backgroundSource: backgroundIndex >= 0 ? backgroundList[backgroundIndex] : ""

    // ---- one unbroken line, in every shape it takes ----
    function even(p) {                                // same number of points, evenly along the line
        let d = [0]; for (let i = 1; i < p.length; i++) d.push(d[i-1] + Math.hypot(p[i][0]-p[i-1][0], p[i][1]-p[i-1][1]))
        const L = d[d.length-1]; let o = [], j = 1
        for (let i = 0; i < n; i++) { const s = L*i/(n-1); while (j < d.length-1 && d[j] < s) j++
            const f = (s-d[j-1])/Math.max(1e-6, d[j]-d[j-1]); o.push([p[j-1][0]+(p[j][0]-p[j-1][0])*f, p[j-1][1]+(p[j][1]-p[j-1][1])*f]) }
        return o }
    function curve(k) {                               // a hand, not a ruler
        let o = []; for (let i = 0; i < k.length-1; i++) { const a = k[Math.max(0,i-1)], b = k[i], c = k[i+1], e = k[Math.min(k.length-1,i+2)]
            for (let s = 0; s < 14; s++) { const u = s/14, u2 = u*u, u3 = u2*u; o.push([0,1].map(q =>
                .5*((2*b[q])+(-a[q]+c[q])*u+(2*a[q]-5*b[q]+4*c[q]-e[q])*u2+(-a[q]+3*b[q]-3*c[q]+e[q])*u3))) } }
        o.push(k[k.length-1]); return o }
    // ---- nature: from this computer. life: from every visit, kept until it's uninstalled ----
    property var nat: []; property var visits: []
    property var strands: []; property var newest: []
    property real side: 0; property real minutes: 0; property real voice: 0
    function trait(i, lo, hi) { return lo+(hi-lo)*(nat[i] === undefined ? .5 : nat[i]) }
    function lived() { return 1-Math.exp(-visits.length/40) }       // fast at first, never finished
    function lean() { return trait(29,-.16,.16)*190 }               // how far its middle sits to one side
    function wide() { return trait(0, .84, 1.16) }
    function tall() { return trait(1, .9, 1.1) }
    function rootOf(i, s) { const f = (i*.6180339887+trait(2,0,1)) % 1; const g = 2*f-1, way = Math.floor(trait(26,0,3.99))
        const a = way === 0 ? g*1.85 : way === 1 ? g*.62 : way === 2 ? Math.sign(g)*(.78+(Math.abs(g)-.5)*.62) : (trait(27,0,1) < .5 ? -1 : 1)*(-.25+f*1.95)
        return Math.max(-1.95, Math.min(1.95, a+s*.2)) }          // a mane, a crest, horns, or all to one side
    function worth(v) { return 1-Math.exp(-(v[1]*.5+v[2]*1.6)) }     // time together, and your voice most of all
    function strand(i, v) {
        const a = rootOf(i, v[0]), e = worth(v), own = (i*.7548776662+trait(3,0,1)) % 1, w = wide()
        const y0 = -30-Math.cos(a)*124*tall(); let x = Math.sin(a)*98*w+trait(29,-.16,.16)*(170-y0), y = -30-Math.cos(a)*124*tall(), dir = a, o = [[x, y]], more = []
        const len = (20+118*e)*(.55+.75*lived())*(.7+.6*own)*trait(28,.75,1.3), steps = 16, step = len/steps
        const curl = trait(4,-2.6,2.6)*(.5+own), wave = trait(5,0,1.1), beat = trait(6,.4,1.5), fall = trait(7,-.05,.13)
        const forks = Math.floor(trait(8,0,2.99))
        for (let k = 1; k <= steps; k++) { dir += curl/steps+Math.sin(k*beat+own*6)*wave/3+Math.sin(dir)*fall; x += Math.sin(dir)*step; y -= Math.cos(dir)*step; o.push([x,y])
            if (forks && len > 34 && (k === 9 || (forks > 1 && k === 5))) { const s = k === 9 ? 1 : -1; let d = dir+s*trait(9,.4,1.1), p = x, q = y, b = [[p,q]]
                for (let m = 0; m < 6; m++) { d -= s*.09; p += Math.sin(d)*step*.9; q -= Math.cos(d)*step*.9; b.push([p,q]) } more.push(b) } }
        const tip = trait(10,0,1), z = (2+7*e)*(.7+.6*trait(11,0,1))       // what it ends in: nothing, a petal, or a bead
        if (tip > .33) { let b = [], c = Math.cos(dir), s = Math.sin(dir), slim = tip > .7 ? 1 : .42
            for (let m = 0; m <= 12; m++) { const g = m/12*Math.PI*2, u = z*(1-Math.cos(g)), h = z*slim*Math.sin(g); b.push([x+s*u+c*h, y-c*u+s*h]) } more.push(b) }
        return [o].concat(more).map(l => l.map(p => Qt.point(p[0], p[1]))) }
    function grow() { let all = []; for (let i = 0; i < visits.length-1; i++) all = all.concat(strand(i, visits[i])); strands = all; growNewest() }
    function growNewest() { const i = visits.length-1; newest = i < 0 ? [] : strand(i, visits[i]) }
    function remember() { const l = JSON.parse(growth.all()); nat = l.nature; visits = l.visits }
    function dents() {                                // each visit presses the face a little; talking pushes out, silence in
        let d = []; for (let k = 0; k < 64; k++) { const a = -Math.PI+k/63*2*Math.PI; let s = 0
            for (let i = 0; i < visits.length; i++) { const q = (a-rootOf(i, visits[i][0]))/.3; if (q*q < 9) s += (visits[i][2] > .05 ? 5+7*worth(visits[i]) : -4)*Math.exp(-q*q) } d.push(s) }
        const ease = 1/Math.sqrt(1+visits.length/6), top = d.slice(12,52), mean = top.reduce((x,y) => x+y, 0)/top.length
        return d.map((v,k) => { const a = Math.abs(-Math.PI+k/63*2*Math.PI), f = Math.max(0, Math.min(1, (2.5-a)/1.1)); return 26*Math.tanh((v-mean)*ease/20)*f*f*(3-2*f) }) }
    function arrow() { const c = Math.cos(trait(12,-.16,.16)), s = Math.sin(trait(12,-.16,.16)), z = 1+.4*lived(), arrowLength = 17+trait(13,-2,3)+5*lived()
        return even([[0,0],[0,arrowLength],[4,13.2],[6.6,19.4+4*lived()],[9.2,18.3+4*lived()],[6.6,12.2],[12,12],[0,0]].map(p => [(p[0]*c-p[1]*s)*z,(p[0]*s+p[1]*c)*z])) }
    readonly property var letters: ({
        h: [[0,0],[.34,.8],[.6,1.75],[.5,2.15],[.32,1.8],[.26,.9],[.24,.02],[.3,.45],[.52,.9],[.76,.92],[.86,.6],[.88,.2],[1.02,0],[1.22,.14]],
        e: [[0,.14],[.3,.36],[.56,.7],[.48,.98],[.24,.86],[.14,.46],[.28,.08],[.58,.0],[.9,.26]],
        l: [[0,.14],[.32,.85],[.54,1.8],[.42,2.15],[.24,1.75],[.2,.6],[.34,.04],[.62,.14]],
        o: [[0,.14],[.3,.7],[.62,.98],[.34,.94],[.14,.5],[.32,.04],[.64,.1],[.78,.55],[.62,.95],[.74,.82],[1.06,.86]],
        i: [[0,.14],[.26,.96],[.26,.35],[.4,.02],[.68,.14]],
        y: [[0,.26],[.2,.92],[.24,.45],[.44,.08],[.7,.24],[.86,.95],[.86,.2],[.76,-.75],[.52,-1.05],[.34,-.75],[.62,-.2],[1.35,.5]] })
    function written(w) {
        let k = [], at = 0; for (const ch of w) { const g = letters[ch]; if (!g) continue
            for (let i = k.length ? 1 : 0; i < g.length; i++) k.push([at+g[i][0], -g[i][1]]); at += g[g.length-1][0] }
        const S = 118; const slant = trait(14,-.28,.34)*(.5+.8*lived()); return even(curve(k).map(p => [(p[0]-at/2-p[1]*slant)*S, (p[1]+.55)*S*trait(15,.85,1.15)])) }
    function face() {                                 // shoulder, throat, jaw, crown, and down the other side
        const half = [[-190,262],[-128,236],[-66,206],[-54,160],[-62,122],[-94,72],[-112,8],[-112,-62],[-88,-128],[-44,-164],[0,-174]]
        const press = dents(), w = wide(), h = tall(), u = trait(16,0,6.3), v = trait(17,0,6.3), jaw = trait(18,.86,1.16), sh = trait(19,-34,38), tilt = trait(29,-.16,.16)
        return even(curve(half.concat(half.slice(0,-1).reverse().map(p => [-p[0], p[1]])))).map(p => {
            const k = Math.max(0, Math.min(1, (150-p[1])/70)), a = Math.atan2(p[0], -(p[1]+30)), low = Math.max(0, 1-Math.abs(p[1]-75)/70)
            const at = (a+Math.PI)/(2*Math.PI)*63, i0 = Math.floor(at), g = (press[i0]+(press[Math.min(63,i0+1)]-press[i0])*(at-i0))*k+(Math.sin(2*a+u)*4+Math.sin(3*a+v)*3)*k
            return [tilt*Math.max(0, 170-p[1])+p[0]*(1+(w-1)*k)*(1+(jaw-1)*low)+Math.sin(a)*g, (p[1] < 0 ? p[1]*h : p[1])-Math.cos(a)*g*Math.max(0, Math.min(1, (90-p[1])/90))+(p[1] > 200 ? sh*(p[1]-200)/62 : 0)] }) }

    // ---- a body for each way you use it. Vague at first, itself once it's sure ----
    function vessel(kind) {
        const e = .3+.7*((table.grown.sure || {})[kind] || 0), D = 180/Math.PI, w = wide(), h = tall(), press = dents(), tilt = trait(29,-.16,.16)
        const box = (a, p) => Math.pow(Math.pow(Math.abs(Math.sin(a)), p)+Math.pow(Math.abs(Math.cos(a)), p), -1/p), bump = (d, at, wide) => Math.exp(-Math.pow((d-at)/wide, 2))
        let seed = 7; for (const c of kind) seed = (seed*31+c.charCodeAt(0)) % 9973
        const forms = { talk: a => 1, reckon: a => box(a, 1.15)*1.16, part: a => .74+.36*Math.abs(Math.cos(2.5*a)),
            code: a => box(a, 5)*.94+.3*bump(Math.abs(a)*D, 90, 8), read: a => box(a, 6)*.93-.17*bump(Math.abs(a)*D, 0, 15)-.09*bump(180-Math.abs(a)*D, 0, 15), paper: a => box(a, 9)*.92,
            tools: a => .92+.13*Math.tanh(3*Math.cos(6*a)), keep: a => box(a, 3)*1.02-.26*bump(Math.abs(a)*D, 40, 11), write: a => .8+.12*Math.cos(a+Math.PI)+.55*bump(Math.abs(a)*D, 0, 17), steps: a => .84+.3*(((a/(2*Math.PI)+1)*7) % 1) }
        const own = a => { let v = .98; for (let k = 2; k < 7; k++) v += .11*Math.sin(k*a+seed*k)*(((seed>>k)&1) ? 1 : .35); return v }
        const f = forms[kind] || own; let o = []
        for (let i = 0; i <= 360; i++) { const a = -Math.PI+i/360*2*Math.PI, q = 1+(f(a)-1)*e, d = press[Math.min(63, Math.round(i/360*63))]*.6
            const x = Math.sin(a)*(112*q*w+d), y = -28-Math.cos(a)*(122*q*h+d); o.push([x+tilt*(60-y)*.5, y]) }
        return even(o) }
    property string shapeKind: ""
    function settle(kind) { shapeKind = kind; become(vessel(kind || "talk")) }
    property var wondering: Timer { interval: 260; onTriggered: if (being.mood === "typing" && being.now.kind && being.now.kind !== being.shapeKind) being.settle(being.now.kind) }
    function typed(w) { typedAt = w ? t : -9; now = w.trim() ? JSON.parse(hand.look(w)) : { kind: "", label: "", sure: 0, live: "" }; wondering.restart() }
    // ---- your rhythm, not your feelings: how even your typing is, and how often you go back. Never kept ----
    property var gaps: []; property int wasLong: 0; property real lastKey: 0; property real steady: .8; property real pace: .3
    property real steadyNow: steady; property real paceNow: pace
    Behavior on steadyNow { NumberAnimation { duration: 1600 } }
    Behavior on paceNow { NumberAnimation { duration: 1600 } }
    function beat(len) { const n = Date.now(), d = n-lastKey, step = len-wasLong; wasLong = len; lastKey = n; if (Math.abs(step) !== 1 || d > 2500) return
        gaps.push([Math.log(Math.max(20, d)), step < 0 ? 1 : 0]); if (gaps.length > 30) gaps.shift(); if (gaps.length < 6) return
        const g = gaps.map(q => q[0]), m = g.reduce((a,b) => a+b, 0)/g.length, sd = Math.sqrt(g.reduce((a,b) => a+(b-m)*(b-m), 0)/g.length), back = gaps.reduce((a,b) => a+b[1], 0)/gaps.length
        steady = Math.max(0, Math.min(1, 1.15-sd*.85-back*1.6)); pace = Math.max(0, Math.min(1, (6.2-m)/2.2)) }
    function tint(i) { const apart = (1-steadyNow)*.3, h = (.93-.05*i+(i-1)*apart+1) % 1; return Qt.hsla(h, .22+.38*paceNow+.2*(1-steadyNow), .075+.045*paceNow+(i === 1 ? .012 : 0), .955) }
    // ---- how a thing went, said with its body before any words ----
    property real ache: 0; property real joy: 0; Behavior on ache { NumberAnimation { duration: 1100; easing.type: Easing.InOutQuad } }
    function sense(ok) { if (ok === false) ache = 1; else { ache = 0; joy = 1 } }
    property bool wanted: false                       // you clicked its line, so it may have the keyboard
    // ---- the bigger it grows, the heavier it moves ----
    property real fed: 0; property real grownBig: 1+.6*fed; Behavior on grownBig { NumberAnimation { duration: 1800; easing.type: Easing.OutElastic } }
    readonly property bool formed: mood === "typing" || mood === "curious"
    property real restScale: mood === "typing" ? .62*grownBig : mood === "curious" ? .3*grownBig : 1; Behavior on restScale { NumberAnimation { duration: 700; easing.type: Easing.InOutCubic } }
    readonly property real bodyScale: restScale*(formed ? me.size : 1)
    property real deskX: 0; property real deskY: 0    // the desk hangs from it on a cord and trails a little behind
    property real quietFor: 0
    readonly property real deskLean: mood === "typing" ? deskX-x : 0; readonly property real deskDrop: deskY-y; readonly property real deskGap: 40+76*bodyScale/.62*.9
    property var roam_: Roam { id: roam }
    property var meal: []; property real chew: 9
    function eat(txt, gx, gy) { let o = []; const L = txt.replace(/\s+/g, " "); for (let i = 0; i < L.length && o.length < 220; i += Math.max(1, Math.floor(L.length/220))) if (L[i] !== " ") o.push({ c: L[i], x: gx+(o.length*47 % 300)-150, y: gy+(o.length*29 % 46), s: o.length*.009 }); meal = o; chew = 0 }
    function wander() { ear.close(); hearing = false; busy = false; wanted = false; said = ""; wants = ""; yours = ""; under = ""; ache = 0; table.keep(); growth.keep(); blank = 1; fed = hand.fed(); feel("curious"); roam.step = 0; roam.until = 0; roam.why = "window"; settle(roam.win ? roam.shapes[roam.win.what] : "talk") }
    function called() { if (mood === "curious") { touchable = true; openDesk(true) } }
    property var chewing: FrameAnimation { running: being.meal.length > 0; onTriggered: { const was = being.chew; being.chew += Math.min(.05, frameTime); if (being.chew > 1 && was <= 1) being.joy = .9; if (being.chew > being.meal.length*.009+1.2) { being.meal = []; being.chew = 9; being.joy = 1; being.fed = hand.fed() } } }
    property bool restored: false
    function openDesk(near) {
        if (mood === "typing" || !touchable) return
        quietFor = 0; fed = hand.fed(); deskX = x; deskY = y; if (near) wanted = true
        hearing = mood === "listening"; mood = "typing"; since = 0; said = ""; wants = ""; yours = ""; under = ""; busy = false; blank = 1        // mood first, so the line never blinks out from under you
        if (!restored) { restored = true; table.restore() } else table.refresh()
        settle("talk") }
    function talkToggle() { if (hearing) { ear.close(); hearing = false; busy = false } else { hearing = true; if (!ear.open()) hearing = false } }
    function settleTorn(pid) {                        // let go of a torn piece: on another one, on the desk, or in the open
        const b = table.get(pid); if (!b) return; const cx = b.gx+60, cy = b.gy+10
        if (Math.hypot(cx-x, cy-(y-17)) < 105*bodyScale) { table.feed(pid, cx, cy); return }        // dropped on its face: food
        for (let i = table.bits.count-1; i >= 0; i--) { const o = table.bits.get(i); if (o.pid !== pid && o.torn && cx > o.gx-30 && cx < o.gx+400 && cy > o.gy-10 && cy < o.gy+130) { table.joinTo(o.pid, pid, false); return } }
        if (Math.abs(cx-deskX) < deskWide/2 && cy > deskY+deskGap-12 && cy < deskY+deskGap+53) { const i = table.at(pid); table.bits.setProperty(i, "torn", false); table.front = pid; table.count(); return }   // back on the line
        if (table.front >= 0 && Math.abs(cx-deskX) < deskWide/2 && cy > deskY+deskGap+108 && cy < deskY+deskGap+330) { table.joinTo(table.front, pid, false); return }
        const s = screenAt(cx, cy), i = table.at(pid); table.bits.setProperty(i, "scr", table.screenIndex(s))
        table.bits.setProperty(i, "gx", Math.max(s.virtualX, Math.min(s.virtualX+s.width-(b.kind === "code" || b.kind === "paper" ? 570 : 410), b.gx))); table.bits.setProperty(i, "gy", Math.max(s.virtualY, Math.min(s.virtualY+s.height-180, b.gy))); table.count() }

    function become(shape) { from = line.length ? line.map(p => [p[0], p[1]]) : shape; to = shape; mix = 0 }
    function showface() { become(face()); mix = 1 }   // at once, for rehearsals
    function feel(m) { mood = m; since = 0 }
    function screenAt(gx, gy) { for (const s of Qt.application.screens) if (gx >= s.virtualX && gx < s.virtualX+s.width && gy >= s.virtualY && gy < s.virtualY+s.height) return s
        return Qt.application.screens[0] }
    function openGround() {                           // somewhere on your screen that isn't under your hand
        const s = screenAt(px, py), left = px-s.virtualX < s.width/2
        tx = s.virtualX + s.width*(left ? .66 : .34); ty = s.virtualY + s.height*.46 }
    function leaveNow() { if (mood === "leaving") return; ear.close(); hearing = false; table.keep(); blank = 0; wants = ""; said = ""; yours = ""; busy = false; under = ""; growth.keep(); become(arrow()); feel("leaving"); touchable = false }
    property bool touchable: false

    function share() { growth.feel(side, minutes, voice); if (visits.length) visits[visits.length-1] = [side, minutes, voice] }
    property var seasons: Timer { interval: 250; repeat: true; running: being.blank > 0; property int n: 0
        onTriggered: { being.minutes += .25/60; if (being.mood === "listening" || being.hearing) being.voice += ear.level*.25/60*4; being.share(); being.growNewest()
            if (++n % 40 === 0) growth.keep() } }
    function heard(w) {
        busy = false; mind.noted(w)
        if (w && mind.dictating()) { if (mood === "typing") { if (hearing) mind.say(w, "talk") } else { yours = w; mind.hear(w) } return }
        if (mood === "typing") { if (!hearing) return; if (!w) { table.tell("I heard you, but not the words. Say it again?"); return }
            if (/^(please )?(go away|goodbye|bye|bye bye|you can go)( now| please)?$/.test(w.toLowerCase().replace(/[^a-z' ]/g, "").trim())) { leaveNow(); return }
            table.send(w); return }
        if (mood !== "listening") return
        if (!w) { under = "I heard you, but not the words. Say it again?"; return }
        yours = w; const q = w.toLowerCase().replace(/[^a-z' ]/g, "").trim()
        if (/^(please )?(go away|leave|goodbye|bye|bye bye|you can go|go)( now| please)?$/.test(q)) { leaveNow(); return }
        if (/^copy (your (answer|words)|what you (just )?said)$/.test(q)) { under = mind.copy() ? "Copied. Paste it anywhere." : "There's nothing to copy yet."; return }
        if (JSON.parse(hand.look(w)).kind === "code") { openDesk(true); if (mood === "typing") { table.send(w); return } }
        busy = true; growth.talked(); mind.hear(w) }
    function yes() {
        if (mood === "asking") { said = ""; if (ear.open()) { wants = ""; growth.welcomed(); under = "I'm listening. Your words stay on this computer, and I forget them when I go.\nTouch me again, or say goodbye, and I'll leave."; feel("listening") } }
        else if (mood === "listening" || mood === "sorry") leaveNow(); else if (mood === "typing") talkToggle(); else if (mood === "curious") openDesk(true) }

    function breathe(dt) {
        t += dt; becoming(dt); since += dt*haste; backgroundClock += dt; const u = Math.min(1, dt*60)
        if (backgroundList.length > 1 && backgroundClock > 24) {
            backgroundClock = 0
            backgroundOffset = (backgroundOffset + 1) % backgroundList.length
        }
        if (mood === "unborn") {
            if (px < 0) return
            if (bornX < 0) { bornX = px; bornY = py }
            if (Math.hypot(px-bornX, py-bornY) > 46 || since > 5) { remember(); growth.arrive(); remember(); x = bornX; y = bornY; line = arrow(); to = line; from = line; mix = 1; feel("still") }
            return }
        presence += ((mood === "leaving" && since > 1.6 ? 0 : 1)-presence)*.08*u
        if (mood === "leaving" && presence < .02) { Qt.quit(); return }
        // still: left behind. shadowing: it noticed you.
        if (mood === "still" && since > 1.3) feel("shadowing")
        if (mood === "still") { tx = bornX; ty = bornY }
        if (mood === "shadowing" || mood === "leaving") { const d = Math.hypot(px-x, py-y) || 1; tx = px-(px-x)/d*54; ty = py-(py-y)/d*54 }
        if (mood === "shadowing" && since > 7) { openGround(); feel("restless") }
        if (mood === "restless") { if (since > 3.4) { become(written(word)); feel("greeting") } }
        if (mood === "greeting" && since > 5.6) { side = Math.max(-1, Math.min(1, (px-x)/600)); share(); grow(); become(face()); feel("facing") }
        if (mood === "facing") { if (since > 1.9) blank = 1; if (since > 4.6) { wants = "can i speak"; feel("asking"); touchable = true } }
        if (mood === "asking") { if (said !== wants) said = wants.slice(0, Math.floor(since*9)); else if (since > 2.6) under = "Touch my face for yes, or type below.\nI'll go if you'd rather not."
            if (since > 34) wander() }                // you didn't answer, and that's fine: it keeps you company
        if (mood === "curious") { touchable = roam.lingering; roam.go(dt) }
        if (mood === "typing") {                      // it comes along, desk and all, but only once you've really gone elsewhere
            quietFor = hearing || table.waiting || now.kind !== "" || meal.length ? 0 : quietFor+dt
            const away = Math.hypot(px-deskX, py-(deskY+240)) > 620 || screenAt(px, py) !== screenAt(x, y) && screenAt(px, py).virtualX !== screenAt(x, y).virtualX, go = quietFor > 4 && away, s = go ? screenAt(px, py) : screenAt(x, y)
            tx = Math.max(s.virtualX+400, Math.min(s.virtualX+s.width-400, go ? px : x)); ty = s.virtualY+Math.min(200, s.height*.2)
            const lag = 1-Math.pow(.9, u); deskX += (x-deskX)*lag; deskY += (y-deskY)*lag }
        // it moves the way a body does, with weight
        const heavy = 1+1.4*fed+.5*lived(), far = Math.hypot(tx-x, ty-y), ease = mood === "shadowing" || formed ? .35+.65*Math.min(1, far/420) : 1       // it eases off as it nears you
        const k = (mood === "shadowing" ? .012 : mood === "leaving" ? .02 : mood === "curious" ? .0075 : .006) * trait(23, .8, 1.25)*ease/heavy*me.speed, drag = mood === "shadowing" ? .87 : .9
        vx = (vx+(tx-x)*k*u)*Math.pow(drag, u); vy = (vy+(ty-y)*k*u)*Math.pow(drag, u); x += vx*u; y += vy*u
        mix = Math.min(1, mix+dt*haste/(mood === "greeting" ? 2.5 : formed ? 1 : 2.2))
        const loose = mood === "restless" ? Math.min(1, since/2.6) : mood === "greeting" || mood === "facing" || mood === "leaving" ? Math.pow(1-mix, 1.2) : formed ? .4*(1-mix) : 0
        const heard = mood === "listening" || hearing ? ear.level : 0, big = mood === "restless" ? 16+70*loose : 34*loose
        joy = Math.max(0, joy-dt*.9); const closing = formed, sp = mood === "curious" ? Math.min(1, Math.hypot(vx, vy)/9) : 0, ang = Math.atan2(vy, vx), ca = Math.cos(ang), sa = Math.sin(ang); let o = new Array(n)
        for (let i = 0; i < n; i++) {
            const f = i/(n-1), m = Math.max(0, Math.min(1, mix*1.7-f*.7)), e = m*m*(3-2*m)      // the line arrives from one end, like writing
            const a = from[i] || to[i], b = to[i], w = Math.sin(f*Math.PI)
            const churn = mood === "typing" && (table.waiting || busy) ? 5 : 1, breath = me.wobble*churn*((formed || mood === "facing" || mood === "asking" || mood === "listening") ? trait(24, 1, 2.6) : 0)
            o[i] = [a[0]+(b[0]-a[0])*e + Math.sin(f*7.3+t*1.3)*big*loose*w + Math.sin(f*19-t*2.1)*big*.3*loose*w + Math.sin(f*9+t*.9)*breath + Math.sin(f*60+t*17)*heard*16*w + Math.sin(f*Math.PI*2)*Math.sin(joy*Math.PI*3)*joy*-13,
                    a[1]+(b[1]-a[1])*e + Math.cos(f*6.1-t*1.1)*big*loose*w + Math.sin(f*23+t*1.7)*big*.3*loose*w + Math.cos(f*8-t*.8)*breath + Math.cos(f*54-t*15)*heard*16*w + Math.cos(f*Math.PI*2)*Math.sin(joy*Math.PI*3)*joy*13 + (closing ? ache*(20*Math.pow((a[0]+(b[0]-a[0])*e)/100, 2)+9*Math.sin(f*31)*Math.max(0, Math.sin(f*Math.PI*2-1.2))) : 0)] }
        if (formed && me.pointed > .005) for (const q of o) { const cy = q[1]+28, s = 1+me.pointed*Math.cos(Math.round(me.points)*Math.atan2(q[0], -cy)); q[0] *= s; q[1] = cy*s-28 }
        if (sp > .02) for (const q of o) { const cy = q[1]+28, al = q[0]*ca+cy*sa, ac = -q[0]*sa+cy*ca, st = al*(1+.42*sp*me.stretch), sq = ac*(1-.24*sp*me.stretch); q[0] = st*ca-sq*sa; q[1] = st*sa+sq*ca-28 }      // it stretches toward what it's curious about
        line = o }

    property var link: Connections { target: pointer
        function onMoved(a, b) { being.px = a; being.py = b }
        function onLeave() { being.leaveNow() } function onWindow(s) { roam.saw(s) } function onCall() { being.called() } }
    property var answers: Connections { target: mind; function onAnswered(a) { being.busy = false; if (being.mood === "listening") being.under = a } }
    property var wrong: Connections { target: ear; function onHeard(w) { being.heard(w) } function onThinking() { being.busy = true }
        function onFailed(why) { ear.close(); being.busy = false; if (being.mood === "typing") { being.hearing = false; table.tell(why); return } being.yours = ""; being.under = why+"\nTouch me and I'll go."; being.feel("sorry") } }

    property var bodies: Instantiator {
        model: Qt.application.screens
        delegate: Window {
            id: win
            required property var modelData
            screen: modelData; x: modelData.virtualX; y: modelData.virtualY; width: modelData.width; height: modelData.height; visible: false; color: "transparent"
            flags: Qt.FramelessWindowHint; required property int index
            Shell.Window.layer: Shell.Window.LayerOverlay
            Shell.Window.anchors: Shell.Window.AnchorTop | Shell.Window.AnchorBottom | Shell.Window.AnchorLeft | Shell.Window.AnchorRight
            Shell.Window.exclusionZone: -1
            Shell.Window.keyboardInteractivity: being.wanted && being.touchable && win.deskHere ? Shell.Window.KeyboardInteractivityOnDemand : Shell.Window.KeyboardInteractivityNone   // only when you click it
            Shell.Window.scope: "second"
            readonly property real ox: being.x-modelData.virtualX
            readonly property real oy: being.y-modelData.virtualY
            readonly property bool here: being.mood !== "unborn" && ox > -560 && ox < width+560 && oy > -560 && oy < height+560
            readonly property bool desking: being.touchable && being.mood !== "facing" && being.mood !== "curious" && (being.mood !== "asking" || being.under !== "") || being.mood === "typing"
            readonly property bool deskHere: desking && ox >= 0 && ox < width && oy >= 0 && oy < height
            function reach() { let more = []; const r = table.scissors ? 14 : 0       // room for a cut to begin outside the paper
                if (being.touchable && deskSpot.item) more.push([deskSpot.x-r, deskSpot.y, deskSpot.item.width+2*r, deskSpot.item.height])
                if (being.mood === "typing") for (let i = 0; i < loose.count; i++) { const c = loose.itemAt(i); if (c && c.visible) more.push([c.x-r, c.y, c.width+2*r, c.height+r]) }
                const k = being.bodyScale
                if (being.touchable) skin.only(win, ox-125*k, oy-190*k, 250*k, 345*k, JSON.stringify(more)); else skin.only(win, -9, -9, 1, 1, "[]") }
            Component.onCompleted: { screen = modelData; reach(); visible = true }
            Connections { target: being; function onTouchableChanged() { win.reach() } }
            Timer { interval: 80; running: being.touchable; repeat: true; onTriggered: win.reach() }

            Item {
                visible: win.here; x: win.ox; y: win.oy; opacity: being.presence
                readonly property var pts: win.here ? being.line.map(p => Qt.point(p[0], p[1])) : []
                id: body; transformOrigin: Item.TopLeft; scale: being.bodyScale; rotation: being.formed ? being.me.tilt : 0
                readonly property bool closed: being.formed
                function chin() { let a = null, b = null; for (let i = 0; i < pts.length; i++) if (being.to[i][1] < 118) { if (!a) a = pts[i]; b = pts[i] }
                    let o = []; if (a) for (let k = 1; k < 12; k++) { const q = k/12*Math.PI, m = (1-Math.cos(q))/2; o.push(Qt.point(b.x+(a.x-b.x)*m, b.y+(a.y-b.y)*m+Math.sin(q)*34)) } return o }
                // everything your visits have grown, behind the face
                Shape { preferredRendererType: Shape.CurveRenderer; opacity: being.blank; transformOrigin: Item.TopLeft; scale: body.closed ? .84 : 1; rotation: Math.sin(being.t*.5)*.9
                    Behavior on opacity { NumberAnimation { duration: 2600 } }
                    ShapePath { strokeColor: "#90121513"; strokeWidth: 4.4; fillColor: "transparent"; capStyle: ShapePath.RoundCap; PathMultiline { paths: win.here ? being.strands : [] } }
                    ShapePath { strokeColor: Qt.hsla([.94,.1,.42,.56,.73,.02,.86,.13][Math.floor(being.trait(20,0,7.99))], being.trait(21,.35,.8), .72, .9); strokeWidth: being.trait(22,1.2,2.4); fillColor: "transparent"; capStyle: ShapePath.RoundCap; PathMultiline { paths: win.here ? being.strands : [] } }
                    ShapePath { strokeColor: "#ff8fac"; strokeWidth: 2.4; fillColor: "transparent"; capStyle: ShapePath.RoundCap; PathMultiline { paths: win.here ? being.newest : [] } } }
                // inside the face: nothing yet
                Shape { id: within; preferredRendererType: Shape.CurveRenderer; opacity: being.blank*.94; Behavior on opacity { NumberAnimation { duration: 900 } }
                    ShapePath { strokeWidth: -1; fillColor: "#121513"; PathPolyline { path: being.blank > 0 && body.pts.length ? (body.closed ? body.pts : body.pts.filter((p, i) => being.to[i][1] < 118).concat(body.chin())) : [] } } }
                // the background stays inside the outline, whatever shape that is
                Item { id: cutout; x: -170; y: -220; width: 340; height: 440; visible: false; layer.enabled: scenery.visible
                    Shape { x: 170; y: 220; ShapePath { strokeWidth: -1; fillColor: "#fff"; PathPolyline { path: scenery.visible && body.pts.length ? (body.closed ? body.pts : body.pts.filter((p, i) => being.to[i][1] < 118).concat(body.chin())) : [] } } } }
                Image {
                    id: scenery
                    layer.enabled: visible; layer.effect: MultiEffect { maskEnabled: true; maskSource: cutout; maskThresholdMin: .5; maskSpreadAtMin: 1 }
                    x: -170; y: -220; width: 340; height: 440
                    source: being.backgroundSource
                    visible: being.blank > 0 && being.backgroundIndex >= 0
                    opacity: being.blank * (.11 + .08 * being.lived()) * being.me.picture
                    fillMode: Image.PreserveAspectCrop
                    asynchronous: true; smooth: true; cache: true
                    Behavior on opacity { NumberAnimation { duration: 1400 } }
                }
                Shape { preferredRendererType: Shape.CurveRenderer
                    ShapePath { strokeColor: "#b0121513"; strokeWidth: being.mood === "still" || being.mood === "shadowing" ? 3.6 : 7; fillColor: "transparent"; capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin; PathPolyline { path: body.pts } }
                        ShapePath { strokeColor: being.blend(being.blend(being.ink, Qt.color("#77797a"), being.asGrey), Qt.color("#f4eee2"), being.asCursor); strokeWidth: being.mood === "still" || being.mood === "shadowing" ? 1.7 : being.trait(25, 2.5, 3.9)*being.me.thickness; capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin
                        fillColor: being.mood === "still" || being.mood === "shadowing" ? "#40f4eee2" : "transparent"; PathPolyline { path: body.pts } } }
                Row { anchors.centerIn: parent; anchors.verticalCenterOffset: -22; anchors.horizontalCenterOffset: being.lean(); opacity: being.blank; spacing: 3; Behavior on opacity { NumberAnimation { duration: 900 } }
                    Text { text: being.mood === "typing" ? (being.busy || table.waiting ? "" : being.now.label ? being.now.label+(being.now.sure < .5 ? "?" : "") : "") : being.said; color: "#f4eee2"; font.family: "Noto Serif CJK JP"; font.pixelSize: being.mood === "typing" ? 24 : 27; font.weight: Font.Light; width: being.mood === "typing" ? Math.min(150, implicitWidth) : implicitWidth; wrapMode: Text.Wrap; horizontalAlignment: Text.AlignHCenter }
                    Rectangle { width: 2; height: 32; y: 4; color: "#f4eee2"; visible: being.yours === "" && being.mood !== "typing" && Math.floor(being.t*1.6) % 2 === 0 } }
                Text { x: being.lean()-78*being.wide(); y: -112; width: 156*being.wide(); height: 178; visible: being.yours !== ""; text: being.yours; wrapMode: Text.Wrap; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
                    color: "#f4eee2"; opacity: being.busy ? .55 : 1; font.family: "Noto Serif CJK JP"; font.pixelSize: 25; minimumPixelSize: 9; fontSizeMode: Text.Fit }
                Row { anchors.horizontalCenter: parent.horizontalCenter; y: being.mood === "typing" ? -30 : 92; spacing: 7; visible: being.busy || table.waiting
                    Repeater { model: 3; Rectangle { required property int index; width: 5; height: 5; radius: 3; color: "#ff8fac"; opacity: .25+.75*Math.max(0, Math.sin(being.t*4-index*.8)) } } }
            }
            Item { visible: win.here; x: win.ox; y: win.oy; opacity: being.presence
                Rectangle { id: slip; anchors.horizontalCenter: parent.horizontalCenter; y: 292; width: note.width+34; height: note.height+18; radius: 10; color: "#e6121513"; visible: being.under !== ""
                    Text { id: note; anchors.centerIn: parent; width: Math.min(520, implicitWidth); wrapMode: Text.Wrap; text: being.under; color: "#f4eee2"; font.family: "Noto Serif CJK JP"; font.pixelSize: 16; lineHeight: 1.25; horizontalAlignment: Text.AlignHCenter } }
            }
            MouseArea { readonly property real k: being.bodyScale; x: win.ox-125*k; y: win.oy-190*k; width: 250*k; height: (being.mood === "typing" ? 290 : 345)*k; enabled: being.touchable; acceptedButtons: Qt.LeftButton | Qt.RightButton; cursorShape: Qt.PointingHandCursor
                onClicked: e => e.button === Qt.RightButton ? being.leaveNow() : being.yes() }
            Loader { id: deskSpot; active: win.deskHere; x: Math.max(6, Math.min(win.width-(item ? item.width : 0)-6, win.ox+being.deskLean-(item ? item.width : 0)/2)); y: being.mood === "typing" ? win.oy+being.deskDrop+being.deskGap : win.oy+292+(slip.visible ? slip.height+10 : 0)
                sourceComponent: Component { Desk { win: deskSpot.home; room: win.height-deskSpot.y } }
                property var home: win }
            // the cord it holds the desk by; what it eats travels up it
            Shape { id: cord; visible: being.mood === "typing" && win.deskHere; z: -1; preferredRendererType: Shape.CurveRenderer
                readonly property var way: { if (!visible) return []; const ax = win.ox, ay = win.oy+(114*(1+being.me.pointed*Math.cos(Math.round(being.me.points)*Math.PI))-28)*being.bodyScale, bx = win.ox+being.deskLean, by = win.oy+being.deskDrop+being.deskGap; let o = []
                    for (let i = 0; i <= 24; i++) { const f = i/24, w = Math.sin(f*Math.PI); o.push(Qt.point(ax+(bx-ax)*f+Math.sin(f*6+being.t*2.2)*5*w, ay+(by-ay)*f)) } return o }
                ShapePath { strokeColor: "#c0121513"; strokeWidth: 9+4*being.fed; fillColor: "transparent"; capStyle: ShapePath.RoundCap; PathPolyline { path: cord.way } }
                ShapePath { strokeColor: being.ink; strokeWidth: 2.4+3*being.fed+(being.meal.length ? 2.5*Math.abs(Math.sin(being.t*11)) : 0); fillColor: "transparent"; capStyle: ShapePath.RoundCap; PathPolyline { path: cord.way } } }
            Repeater { model: win.deskHere ? being.meal : []
                Text { required property var modelData; required property int index; readonly property real e: Math.max(0, Math.min(1, (being.chew-modelData.s)/1.1)); readonly property real k: e*e*(3-2*e); readonly property real turn: (1-e)*e*4
                    text: modelData.c; color: Qt.hsva((index*.013+e*.6) % 1, .65, 1, 1); font.family: "Noto Serif CJK JP"; font.pixelSize: 17; opacity: e >= 1 ? 0 : 1; scale: 1.1-.8*k; rotation: 540*k
                    x: modelData.x-win.modelData.virtualX+(being.x-modelData.x)*k+Math.sin(e*8+index)*26*turn; y: modelData.y-win.modelData.virtualY+(being.y-14*being.bodyScale-modelData.y)*k+Math.cos(e*8+index)*18*turn } }
            Shape { id: thread; visible: being.mood === "typing" && table.thread !== null && win.deskHere; preferredRendererType: Shape.CurveRenderer
                readonly property var way: { if (!visible) return []; being.t; const T = table.thread, A = table.views[T.from], B = T.to >= 0 ? table.views[T.to] : null; if (!A || !A.visible) return []
                    const a = A.spot(T.at), b = B && B.visible ? B.mapToItem(null, B.width/2, 4) : Qt.point(a.x-90, a.y+120); let o = []
                    for (let i = 0; i <= 40; i++) { const f = i/40, w = Math.sin(f*Math.PI); o.push(Qt.point(a.x+(b.x-a.x)*f+Math.sin(f*9-being.t*4)*7*w, a.y+(b.y-a.y)*f-60*w+Math.cos(f*7-being.t*3)*7*w)) } return o }
                ShapePath { strokeColor: "#a0121513"; strokeWidth: 6; fillColor: "transparent"; capStyle: ShapePath.RoundCap; PathPolyline { path: thread.way } }
                ShapePath { strokeColor: Qt.hsva((being.t*.35) % 1, .7, 1, table.thread && table.thread.to >= 0 ? 1 : .55); strokeWidth: 2.4; fillColor: "transparent"; capStyle: ShapePath.RoundCap; strokeStyle: table.thread && table.thread.to >= 0 ? ShapePath.SolidLine : ShapePath.DashLine; dashPattern: [1.5, 3]; PathPolyline { path: thread.way } } }
            Repeater { id: loose; model: table.bits; Torn { win: deskSpot.home; index_: deskSpot.home.index } }
        }
    }
    property var clock: FrameAnimation { running: true; property real owed: 0
        onTriggered: { owed += frameTime; if (being.mood === "curious" && being.mix >= 1 && being.joy <= 0 && owed < (Math.hypot(being.vx, being.vy) < .6 ? .06 : .03)) return; const d = Math.min(.066, owed); owed = 0; being.breathe(d) } }      // at rest it breathes gently, so it costs little
}
