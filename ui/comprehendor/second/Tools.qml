import QtQuick
// What you can do with a piece. These appear as there's something to use them on.
Flow {
    id: f; property int pid; property bool torn: false; spacing: 6
    readonly property bool held: table.held === pid
    readonly property var b: { table.looked; table.tabs; return table.get(pid) }
    Word { visible: f.pid >= 0 && table.offer === f.pid; text: "yes, become this"; onTouched: mind.say("yes", "self") }
    Word { visible: f.pid >= 0 && table.offer === f.pid; text: "no, stay as you are"; quiet: true; onTouched: mind.say("no", "self") }
    Word { visible: f.b !== null && f.b.kind === "code"; text: "run it"; onTouched: table.look(f.pid, "run") }
    Word { visible: f.b !== null && f.b.kind === "code" && table.broken(f.pid); text: "mend it"; onTouched: table.mendIt(f.pid) }
    Word { text: "scissors"; lit: table.scissors; onTouched: table.scissors = !table.scissors }
    Word { text: "copy"; quiet: true; onTouched: table.copy(f.pid) }
    Word { visible: f.held; text: ear.level > 0 || being.hearing ? "listening" : "say what to do with it"; lit: being.hearing; onTouched: being.talkToggle() }
    Word { text: "feed it"; quiet: true; onTouched: { table.feed(f.pid, f.torn && f.b ? f.b.gx+200 : being.deskX, f.torn && f.b ? f.b.gy+50 : being.deskY+240) } }
    Word { visible: table.past > 0; text: "undo"; quiet: true; onTouched: table.undo() }
    Word { text: "let it fall"; quiet: true; onTouched: table.fall(f.pid) }
}
