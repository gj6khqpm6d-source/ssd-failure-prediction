"""Check the agent's draft and turn it into the final report.

    python -m src.render_report reports/alarm_reports/MB1_2019-11

The draft (draft.md) contains words plus {{fact_id}} and {{table:table_id}}. It is rejected when
  * a digit is typed by hand (numbers must come from evidence.json; drive-model names like MB1 are fine)
  * an id does not exist, a required id is missing, or a required section is missing
  * something learned after the report date appears outside the appendix
"""
import base64
import html
import json
import re
import sys
from pathlib import Path

import mistune

SECTIONS = ["Summary", "Key decision factors", "Data quality", "Signal profile", "Training process", "Model output",
            "Open alarms", "Track record", "Conflicts between sources", "Missing information",
            "Appendix: learned later"]
TOKEN = re.compile(r"\{\{\s*(table:)?([a-z0-9_]+)\s*\}\}")


def check(draft: str, ev: dict) -> list[str]:
    """Return every problem found (empty list = accepted)."""
    bad, used, section = [], set(), ""
    heads = re.findall(r"^## (.+?)\s*$", draft, re.M)
    need = ev.get("sections", SECTIONS)
    bad += [f"missing section: {s}" for s in need if s not in heads]
    for n, line in enumerate(draft.splitlines(), 1):
        if line.startswith("## "):
            section = line[3:].strip()
        for tab, i in TOKEN.findall(line):
            item = ev["tables" if tab else "facts"].get(i)
            if item is None:
                bad.append(f"line {n}: unknown id {tab}{i}")
                continue
            used.add(tab + i)
            if item["later"] and section != SECTIONS[-1]:
                bad.append(f"line {n}: {tab}{i} was learned after the report date; appendix only")
        rest = re.sub(r"\bM[ABC][12]\b", "", TOKEN.sub("", line))
        if re.search(r"\d", rest):
            bad.append(f"line {n}: number typed by hand: {rest.strip()[:70]}")
    req = [i for i, v in ev["facts"].items() if v["required"]] + [f"table:{i}" for i, v in ev["tables"].items() if v["required"]]
    return bad + [f"required item not used: {i}" for i in req if i not in used]


def render(draft: str, ev: dict) -> str:
    """Fill in the values; every fact gets a numbered source."""
    src: list[str] = []

    def cite(s):
        if s not in src:
            src.append(s)
        return f"[{src.index(s) + 1}]"

    def put(m):
        if m.group(1):
            t = ev["tables"][m.group(2)]
            return f"\n\n{t['md']}\n\nSource: {cite(t['source'])}\n\n"
        f = ev["facts"][m.group(2)]
        return f"{f['text']} {cite(f['source'])}" if f["source"] else f["text"]
    body = TOKEN.sub(put, draft)
    return body + "\n\n## Sources\n\n" + "\n".join(f"- [{i}] {s}" for i, s in enumerate(src, 1)) + "\n"


CSS = """body{margin:0;background:#fcfcfb;color:#0b0b0b;font:15px/1.55 system-ui,"Segoe UI",sans-serif}main{max-width:1000px;margin:0 auto;padding:28px 18px 70px}
h1{font-size:25px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 8px;border-top:1px solid #dedcd6;padding-top:18px}h3{font-size:15px}
.t{overflow-x:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{text-align:left;vertical-align:top;padding:5px 9px;border-bottom:1px solid #dedcd6}th{color:#52514e;font-weight:600}img{max-width:100%;background:#fff}summary{cursor:pointer;font-weight:600;margin:26px 0;padding:10px;border:1px solid #dedcd6;border-radius:6px}
@media(prefers-color-scheme:dark){body{background:#1a1a19;color:#f0efec}h2,th,td{border-color:#383835}th{color:#c3c2b7}a{color:#6da7ec}}@media print{h2{break-after:avoid}tr{break-inside:avoid}}"""


def embed_images(body: str, d: Path) -> str:
    """Put local PNG charts inside the page, so report.html works alone (email, preview, moved file).
    A missing chart raises an error instead of leaving a broken picture."""
    def put(m):
        return 'src="data:image/png;base64,' + base64.b64encode((d / m.group(1)).read_bytes()).decode() + '"'
    return re.sub(r'src="(charts/[a-z0-9_]+[.]png)"', put, body)


def build_html(d: Path) -> str:
    """Check and render the draft in folder d; the agent's draft.md wins over the automatic draft_auto.md."""
    ev = json.loads((d / "evidence.json").read_text(encoding="utf-8"))
    path = d / "draft.md" if (d / "draft.md").exists() else d / "draft_auto.md"
    draft = path.read_text(encoding="utf-8")
    bad = check(draft, ev)
    if bad:
        raise ValueError("REJECTED\n" + "\n".join("- " + b for b in bad))
    md = render(draft, ev)
    if path.name == "draft_auto.md":
        md += "\n*Automatic text; no agent has reviewed this report.*\n"
    (d / "report.md").write_text(md, encoding="utf-8")
    body = mistune.create_markdown(escape=True, plugins=["table", "url"])(md)
    body = body.replace("<table>", '<div class="t"><table>').replace("</table>", "</table></div>")
    body = embed_images(body, d)
    title = html.escape(ev.get("title") or f"{ev['model']} alarm report {ev['month']}")
    (d / "report.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                                   f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style>'
                                   f"</head><body><main>{body}</main></body></html>", encoding="utf-8")
    return path.name


def main() -> None:
    try:
        print(f"ACCEPTED ({build_html(Path(sys.argv[1]))}) -> {Path(sys.argv[1]) / 'report.html'}")
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
