import QtQuick
// Everything lying about: the pieces, what's held, and every step back.
QtObject {
    id: table
    property ListModel bits: ListModel {}
    property int next: 1; property int front: -1; property int held: -1; property bool scissors: false
    property string note: ""; property int past: 0; property var steps: []; property var tags: ({}); property var origin: ({})
    property string lastKind: ""; property var after: ({ tools: [], others: [], label: "" }); property var grown: ({ comfort: 0, hint: "", handles: [], taught: [], sure: {} })
    property int offer: -1; property string mode: ""; property bool waiting: false; property string lastSent: ""

    // ---- code: the light reads it first, then it may run ----
    signal shine(int pid, var data)
    property var readings: ({}); property var outs: ({}); property int looked: 0
    function look(pid, then, slap) { const b = get(pid); if (!b || b.kind !== "code") return
        const d = JSON.parse(hand.read(b.txt)); d.then = then || ""; if (slap) d.slap = slap; readings[pid] = d; if (!then) delete outs[pid]; looked++; Qt.callLater(shine, pid, d) }
    function lit(pid, d) { if (d.ran || d.resting) return; being.sense(d.ok); if (d.ok === false) { tell(d.why); seek(pid, d) } else { if (thread && thread.from === pid) thread = null; if (d.then === "run") { waiting = true; hand.run(String(pid), get(pid).txt) } } }
    // what's missing, shown as a living line to the piece that has it
    property var thread: null; property var views: ({}); property var told: ({})
    function seek(pid, d) { if (!d.needs) { thread = null; return } let to = -1; for (let i = 0; i < bits.count; i++) { const b = bits.get(i); if (b.pid !== pid && b.torn && hand.brings(b.txt, d.needs)) to = b.pid } thread = { from: pid, at: d.at, to: to } }
    function once(m) { if (!told[m]) { told[m] = true; tell(m) } }
    function ran(tag, json) { const pid = parseInt(tag), r = JSON.parse(json); waiting = false; if (at(pid) < 0) return; outs[pid] = r; looked++
        being.sense(r.ok); if (!r.ok) tell(r.why); else if (r.out.length) once("It ran, in a sealed box: no internet, none of your files."); else tell("It ran and had nothing to say.")
        if (!r.ok) { const d = JSON.parse(hand.read(get(pid).txt)); d.ok = false; d.ran = true; d.why = r.why; d.at = r.at; readings[pid] = d; Qt.callLater(shine, pid, d) } }
    function broken(pid) { looked; return readings[pid] !== undefined && readings[pid].ok === false }
    function mendIt(pid) { const b = get(pid), d = readings[pid]; if (!b) return; const m = JSON.parse(hand.mend(b.txt)); if (m[1]) { step(); bits.setProperty(at(pid), "txt", m[0]); look(pid); tell("Mended: "+m[1]+"."); return }
        waiting = true; mind.change("c"+pid, "code", b.txt, "Fix this so it works. The trouble is: "+(d ? d.why : "it doesn't run")+" Change as little as you can. Give back only the code.") }
    function knit(pid, h, rows) {                     // the rest of cut code gets slapped back together
        if (get(pid).kind !== "code") return; const m = JSON.parse(hand.mend(get(pid).txt)); if (m[1]) bits.setProperty(at(pid), "txt", m[0]); look(pid, "", [h, 20*Math.max(1, rows)]); if (m[1]) tell("Slapped back together: "+m[1]+".") }

    function at(pid) { for (let i = 0; i < bits.count; i++) if (bits.get(i).pid === pid) return i; return -1 }
    function get(pid) { const i = at(pid); return i < 0 ? null : bits.get(i) }
    function attached() { let n = 0; for (let i = 0; i < bits.count; i++) if (!bits.get(i).torn) n++; return n }
    property int tabs: 0
    function count() { tabs = attached(); if (tabs && (at(front) < 0 || get(front).torn)) for (let i = 0; i < bits.count; i++) if (!bits.get(i).torn) front = bits.get(i).pid; if (!tabs) front = -1; if (at(held) < 0) held = -1; if (!bits.count) scissors = false; later.restart() }
    function add(kind, txt, torn, gx, gy, scr) { const pid = next++; bits.append({ pid: pid, kind: kind, txt: txt, torn: !!torn, gx: gx || 0, gy: gy || 0, scr: scr || 0 }); if (!torn) front = pid; count(); return pid }
    function drop(pid) { if (thread && (thread.from === pid || thread.to === pid)) thread = null; const i = at(pid); if (i >= 0) bits.remove(i); count() }
    function all() { let o = []; for (let i = 0; i < bits.count; i++) { const b = bits.get(i); o.push({ pid: b.pid, kind: b.kind, txt: b.txt, torn: b.torn, gx: b.gx, gy: b.gy, scr: b.scr }) } return o }
    function dump() { return JSON.stringify(all()) }
    function step() { steps.push(JSON.stringify([all(), front, held])); past = steps.length }
    function undo() { if (!steps.length) return; const s = JSON.parse(steps.pop()); past = steps.length; bits.clear(); thread = null; for (const b of s[0]) bits.append(b); front = s[1]; held = s[2]; count(); tell("") }
    function tell(m) { note = m }
    property Timer later: Timer { interval: 400; onTriggered: table.keep() }
    function keep() { hand.hold(JSON.stringify(all().filter(b => b.torn).map(b => ({ kind: b.kind, txt: b.txt, gx: b.gx, gy: b.gy, scr: b.scr })))) }
    function restore() { for (const b of JSON.parse(hand.pieces())) add(b.kind, b.txt, true, b.gx, b.gy, b.scr < Qt.application.screens.length ? b.scr : 0); refresh() }
    function refresh() { grown = JSON.parse(hand.grown()); after = lastKind ? JSON.parse(hand.after(lastKind)) : { tools: [], others: [], label: "" } }

    // where a new half should land: beside the one it came from, on the same screen
    function beside(pid) { const b = get(pid), wide = b && (b.kind === "code" || b.kind === "paper") ? 590 : 430, s = being.screenAt(being.x, being.y), i = Qt.application.screens.indexOf(s)
        if (b && b.torn) { const q = Qt.application.screens[b.scr]; return [Math.min(b.gx+60, q.virtualX+q.width-480), Math.min(b.gy+110, q.virtualY+q.height-220), b.scr] }
        const right = being.x+being.deskWide/2+30; return [right+wide < s.virtualX+s.width ? right : Math.max(s.virtualX+10, being.x-being.deskWide/2-wide), being.y+200+(bits.count%4)*46, screenIndex(s)] }
    function screenIndex(s) { const S = Qt.application.screens; for (let i = 0; i < S.length; i++) if (S[i].virtualX === s.virtualX && S[i].virtualY === s.virtualY) return i; return 0 }
    function halve(pid, json) { const h = JSON.parse(json); if (!h) { tell("There's nothing on one side of that cut."); return }
        step(); const p = beside(pid), k = get(pid).kind; bits.setProperty(at(pid), "txt", h[0]); held = add(k, h[1], true, p[0], p[1], p[2]); tell(""); knit(pid, h[0].length, 0) }
    function lift(pid, json) { const h = JSON.parse(json); if (!h) { tell("That didn't go round anything."); return }
        if (!h[0]) { held = pid; return }
        step(); const p = beside(pid), k = get(pid).kind; bits.setProperty(at(pid), "txt", h[0]); held = add(k, h[1], true, p[0], p[1], p[2]); origin[held] = { pid: pid, at: h[2] }; once("Cut out. Tell me what to do with it, or drop it on another piece."); knit(pid, h[2], h[1].split("\n").length) }
    function joinTo(a, b, first) { const A = get(a), B = get(b); if (!A || !B || a === b) return; step()
        if (origin[b] && origin[b].pid === a && !first) { bits.setProperty(at(a), "txt", hand.back(A.txt, B.txt, origin[b].at, A.kind)); held = -1; drop(b); thread = null; tell(""); look(a); return }   // it remembers its place
        const j = JSON.parse(first ? hand.join(B.txt, A.txt, B.kind, A.kind) : hand.join(A.txt, B.txt, A.kind, B.kind)); bits.setProperty(at(a), "txt", j[0]); bits.setProperty(at(a), "kind", j[1]); held = -1; drop(b); tell(""); look(a) }
    function tear(pid, gx, gy, s) { bits.setProperty(at(pid), "gx", gx); bits.setProperty(at(pid), "gy", gy); bits.setProperty(at(pid), "scr", screenIndex(s)); bits.setProperty(at(pid), "torn", true); count() }
    function hold(pid) { held = held === pid ? -1 : pid }
    function feed(pid, gx, gy) { const b = get(pid); if (!b) return; const r = JSON.parse(hand.eat(b.txt)); if (!r[0]) { being.sense(false); hand.did("refused", "I wouldn't eat what you gave me, because: "+r[1]); tell(r[1]); untorn(pid); return } step(); hand.did("ate", "I ate what you gave me, and grew a little, because you fed it to me"); being.ache = 0; tell(""); being.eat(b.txt, gx, gy); drop(pid); once(r[1]) }
    function untorn(pid) { const i = at(pid); if (i >= 0 && bits.get(i).torn) bits.setProperty(i, "gy", bits.get(i).gy+190) }
    function fall(pid) { step(); drop(pid); tell("It fell. Undo brings it back.") }
    function copy(pid) { const b = get(pid); if (b) tell(mind.take(b.kind === "reckon" ? hand.reckon(b.txt) || b.txt : b.txt) ? "Copied." : "I couldn't copy that.") }
    function away() { if (scissors) scissors = false; else if (held >= 0) held = -1; else being.wander() }

    function send(text) {
        const w = text.trim(); if (!w) return; tell(""); lastSent = w; being.voice += .04; being.eat(w, being.deskX, being.deskY+being.deskGap+16)
        const q = w.toLowerCase().replace(/[^a-z' ]/g, "").trim()
        if (/^(undo|put (it|that) back|undo that)$/.test(q) && past) { undo(); return }
        if (/^(scissors|cut|let me cut)$/.test(q) && bits.count) { scissors = true; return }
        if (/^(run|run it|run this|go|start it)$/.test(q) && get(held >= 0 ? held : front) && get(held >= 0 ? held : front).kind === "code") { look(held >= 0 ? held : front, "run"); return }
        if (/^(mend|fix|mend it|fix it)$/.test(q) && broken(held >= 0 ? held : front)) { mendIt(held >= 0 ? held : front); return }
        if (held >= 0) { const b = get(held), home = origin[held] && at(origin[held].pid) >= 0 ? origin[held].pid : front
            if (/^(throw|let) (it|this|that) (away|go|fall)$/.test(q)) { fall(held); return }
            if (/^copy( (it|this|that))?$/.test(q)) { copy(held); return }
            const m = /^(put|move|stick) (it|this|that) (at|to|on|in) (the )?(top|start|beginning|end|bottom)$/.test(q)
            if (m && home >= 0 && home !== held) { joinTo(home, held, /top|start|beginning/.test(q)); return }
            waiting = true; mind.change("c"+held, b.kind, b.txt, w); return }
        const k = mode || JSON.parse(hand.look(w)).kind; mode = ""; waiting = true; mind.say(w, k) }
    function retry(kind) { const b = get(front); waiting = true; if (b) { step(); drop(front) } mind.redo(lastKind, kind) }
    function came(tag, kind, text, done) {
        if (done) waiting = false
        if (kind === "quiet") { tell(text); return }   // about what it's doing, not a piece to keep
        if (tag[0] === "c") { const pid = parseInt(tag.slice(1)); if (kind === "nothing") { tell("I couldn't do that just now. Is Ollama running?"); return }
            if (kind === "answer") { add("talk", text); return }
            if (at(pid) < 0) { add("talk", text); return } step(); bits.setProperty(at(pid), "txt", text); later.restart(); look(pid); return }
        if (tag.endsWith("+")) { const f = front; add(kind, text); front = f; return }
        if (tags[tag] === undefined || at(tags[tag]) < 0) { if (tags[tag] !== undefined && !done) return; let c = tags; c[tag] = add(kind, text); tags = c }
        else bits.setProperty(at(tags[tag]), "txt", text)
        if (kind === "paper" && done) tell("This is a copy. Your file isn't touched.")
        if (done) { lastKind = kind; refresh(); being.settle(kind); look(tags[tag]); if (kind === "self") offer = hand.offering() ? tags[tag] : -1 } }
    property Connections ears: Connections { target: mind; function onCame(tag, kind, text, done) { table.came(tag, kind, text, done); if (done && being.hearing && text && kind !== "code" && kind !== "paper" && kind !== "quiet") mouth.speak(text) } }
    property Connections runs: Connections { target: hand; function onRan(tag, json) { table.ran(tag, json) } }
}
