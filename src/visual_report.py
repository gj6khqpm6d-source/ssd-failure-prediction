"""Turn one day's data.json (plus the agent's optional notes.json) into the visual report.html.

    python -m src.visual_report reports/daily/2019-11-14

notes.json = {"main": ["...", ...], "drives": {"<disk_id>": "..."}}. The notes are rejected when they
  * contain a digit (numbers belong to the charts and tables, which code fills in; MB1-style names are fine)
  * miss a detailed drive, name one that is not in the report, or are too long
  * tell the engineer what to do, claim a cause, or call the score a probability
"""
import json
import re
import sys
from pathlib import Path

from src import trend

BANNED = r"\b(replace|ignore|safe|probability|probably|caused by|because of|root cause is|will fail|should|proves?|confirms?|certainly|definitely|guarantees?)\b"
MAX_WORDS = {"main": 60, "drive": 45}


def check_notes(notes: dict, data: dict) -> list[str]:
    bad, ids = [], [str(d["disk_id"]) for d in data["drives"][:data["details"]]]
    if set(notes) != {"main", "drives"} or not isinstance(notes["main"], list) or not isinstance(notes["drives"], dict):
        return ["notes need exactly 'main' (list) and 'drives' (object)"]
    bad += [f"no note for drive {i}" for i in ids if i not in notes["drives"]]
    bad += [f"drive {i} is not in this report" for i in notes["drives"] if i not in ids]
    texts = [("main", " ".join(notes["main"]), MAX_WORDS["main"])]
    texts += [(f"drive {i}", t, MAX_WORDS["drive"]) for i, t in notes["drives"].items()]
    for where, t, limit in texts:
        if re.search(r"\d", re.sub(r"\bM[ABC][12]\b", "", t)):
            bad.append(f"{where}: number typed by hand")
        if m := re.search(BANNED, t, re.I):
            bad.append(f"{where}: '{m.group(0)}' is a decision, a cause or a probability claim")
        if len(t.split()) > limit:
            bad.append(f"{where}: {len(t.split())} words, limit {limit}")
    return bad


def build(d: Path) -> str:
    data = json.loads((d / "data.json").read_text(encoding="utf-8"))
    notes, who = data["auto"], "automatic"
    if (d / "notes.json").exists():
        notes, who = json.loads((d / "notes.json").read_text(encoding="utf-8")), "agent"
        bad = check_notes(notes, data)
        if bad:
            raise ValueError("REJECTED\n" + "\n".join("- " + b for b in bad))
    extra = d / "additions_rendered.json"                # already checked by src/agent/additions.py
    if extra.exists():
        data = {**data, "additions": json.loads(extra.read_text(encoding="utf-8"))["items"]}
    summ = d / "summary_rendered.json"                   # already checked by src/agent/summary.py
    if summ.exists():
        data = {**data, "summary": json.loads(summ.read_text(encoding="utf-8"))}
    text = json.dumps({**trend.add(data), "notes": notes, "notes_by": who}, allow_nan=False).replace("</", "<\\/")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (d / "report.html").write_text(page.replace("__DATA__", text), encoding="utf-8")
    return who


def main() -> None:
    try:
        print(f"ACCEPTED ({build(Path(sys.argv[1]))} notes) -> {Path(sys.argv[1]) / 'report.html'}")
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
