"""What kgirl can do for someone, in their words. Data only: add an entry and the harness can offer it.

`steps` are kgirl modules with arguments. `{request}`, `{folder}` and `{file}` are filled in when a tool is opened.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Need:
    title: str
    phrases: tuple[str, ...]
    steps: tuple[tuple[str, ...], ...]
    requires: tuple[str, ...] = ()       # Python packages this tool cannot run without


NEEDS: dict[str, Need] = {
    "chat": Need("Talk it through with kgirl", (
        "I want to talk", "help me think through a decision", "chat about an idea", "I am not sure where to start",
        "explain something to me", "brainstorm with me"),
        (("harness", "chat", "--dir", "{folder}"),)),
    "code": Need("Preview a code change in this folder", (
        "fix a bug", "fix the failing test", "add a feature to my project", "refactor this function",
        "change the code", "my program crashes"),
        (("harness", "task", "{request}", "--repo", "{folder}"),)),
    "find": Need("Ask about your indexed code", (
        "where is this function defined", "how does this code work", "explain this repository",
        "find the file that handles something", "what calls this class"),
        (("harness", "ask", "{request}"),)),
    "write": Need("Write a long document", (
        "write an essay", "draft a report", "write a story", "blog post about something", "write a long article",
        "help me with a letter"),
        (("harness", "write", "{request}"),)),
    "data": Need("Analyse a data file", (
        "analyse a spreadsheet", "look at my csv", "find trends in my numbers", "chart this data",
        "statistics for a dataset", "spot outliers"),
        (("data_analyzer", "load", "{file}", "--name", "morph"), ("data_analyzer", "insights", "morph")),
        ("sqlmodel",)),
    "web": Need("Open the full kgirl screen in your browser", (
        "open the web app", "show me everything in one place", "graphical interface", "dashboard of all tools",
        "I prefer clicking buttons"),
        (("studio", "--open"),)),
    "terminal": Need("Open the beginner-friendly terminal screen", (
        "I am new to this", "beginner", "make it simple", "first time using kgirl", "terminal app",
        "guide me step by step"),
        (("flotensuation", "--beginner", "--dir", "{folder}"),)),
    "health": Need("Check that everything works", (
        "something is broken", "is everything working", "diagnose my setup", "health check", "kgirl is not responding",
        "check my installation"),
        (("harness", "doctor"),)),
    "controls": Need("See services and settings", (
        "change my settings", "what is running right now", "turn off a service", "which model is being used",
        "what is kgirl allowed to do", "manage permissions"),
        (("control", "status"),)),
    "past": Need("Look back at earlier conversations", (
        "what did we talk about yesterday", "continue where we left off", "find an old conversation",
        "my chat history", "what was I working on"),
        (("harness", "convo", "list"),)),
    "rescue": Need("Find unfinished work from other coding agents", (
        "recover lost work", "unfinished changes from another agent", "a session crashed", "stale work",
        "did I forget to commit something"),
        (("harness", "rescue", "scan"),)),
    "rules": Need("Write a safety hook", (
        "block a dangerous command", "stop agents from deleting files", "write a hook", "warn me before pushing",
        "protect a folder from changes"),
        (("hookdept", "{request}"),)),
    "learning": Need("See how kgirl's own models are learning", (
        "how is training going", "did the nightly run improve the model", "status of the learner",
        "dual mind progress", "is kgirl getting better"),
        (("dual", "status"),)),
    "truth": Need("Check the disclosure record", (
        "what has kgirl disclosed", "audit trail", "proof of what the model said", "verify the evidence record",
        "transparency log"),
        (("truth", "status"),)),
    "vitals": Need("See kgirl's energy and recent results", (
        "how is kgirl feeling", "recent success rate", "why is kgirl using so few agents", "metabolism",
        "energy reserve"),
        (("harness", "vitals"),)),
    "maths": Need("Re-check the fractal law maths", (
        "verify the equations", "emergent fractal law", "run the maths checks", "test the theory numerically",
        "scaling law proof"),
        (("efl", "verify"),)),
    "memory-lab": Need("Run the working memory experiments", (
        "working memory research", "information geometry", "curvature of the model", "iwme claims",
        "attention experiment"),
        (("iwme", "verify", "--fast"),)),
    "assay": Need("Simulate the tumour marker assay", (
        "cancer marker assay", "tumor cells detection", "biosensor simulation", "cea and afp",
        "medical lab protocol"),
        (("nihiline", "protocol"),)),
    "design-search": Need("Evolve a better assay design", (
        "optimise a design", "evolutionary search", "explore many design options", "best parameters for the assay",
        "find diverse solutions"),
        (("evolve", "assay"),)),
    "life": Need("Run the artificial life simulation", (
        "simulate living systems", "artificial life", "how does a system survive shocks", "life equation",
        "watch an ecosystem"),
        (("life", "demo"),)),
    "reactor": Need("Inspect the reactor physics data", (
        "nuclear reactor", "neutron physics", "fuel rods", "power plant simulation", "enrichment data"),
        (("neutronics", "info"),)),
    "drills": Need("Put kgirl through practice drills", (
        "practice exercises for kgirl", "stress test the loop", "training camp", "run the drills",
        "test how it learns from mistakes"),
        (("camp",),)),
    "identity": Need("See how kgirl keeps a stable identity", (
        "is it still the same model", "model identity", "has the personality drifted", "measure drift",
        "vessel demo"),
        (("vessel", "demo"),)),
}

# Words in a request that tighten the session. Only changes that reduce access are allowed here.
CUES: tuple[tuple[tuple[str, ...], dict[str, str], str], ...] = (
    (("private", "privately", "confidential", "offline", "sensitive", "secret", "local only", "no cloud"),
     {"local-only": "on", "cloud-code": "off", "cloud-chat": "off"},
     "Only models on this computer will be used"),
    (("read only", "just look", "don't change", "do not change", "don't touch", "without changing"),
     {"agent-apply": "off", "desktop": "off"},
     "Chat can't control your desktop, and other agents can't change files through kgirl"),
)
