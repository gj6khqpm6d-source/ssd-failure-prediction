"""Draw docs/architecture.svg (the README diagram).   python docs/make_architecture.py

Hand-placed SVG instead of mermaid: GitHub shows a tall mermaid chart in a short frame, and an image controls the design.
Every number here is quoted from README.md / reports/agent_eval/summary/results.md; change them there first.
"""
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1240, 690
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'Cascadia Mono', Consolas, monospace"
BLUE, TEAL, VIOLET, RED, GREEN, GREY = "#1F6FEB", "#0E8A8C", "#7C3AED", "#CF222E", "#1A7F37", "#6E7781"
TINT = {BLUE: "#EEF4FF", TEAL: "#E8F6F6", VIOLET: "#F4EFFE"}
COL = [36 + i * 188 for i in range(5)]          # box left edges
BW, BH, HEAD = 168, 112, 28

out = []


def t(x, y, s, size=12, color="#1F2328", weight=400, anchor="start", mono=False, extra=""):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}" '
               f'font-family="{MONO if mono else FONT}" {extra}>{escape(s)}</text>')


def box(x, y, color, n, title, lines, code, tag=None):
    """White card with a solid coloured header: step number, title, three lines, a file or output in monospace."""
    out.append(f'<rect x="{x}" y="{y}" width="{BW}" height="{BH}" rx="10" fill="#FFFFFF" stroke="{color}" stroke-width="1.6" filter="url(#sh)"/>')
    out.append(f'<path d="M{x} {y + HEAD} V{y + 10} Q{x} {y} {x + 10} {y} H{x + BW - 10} Q{x + BW} {y} {x + BW} {y + 10} V{y + HEAD} Z" fill="{color}"/>')
    out.append(f'<circle cx="{x + 16}" cy="{y + 14}" r="9" fill="#FFFFFF" fill-opacity=".25"/>')
    t(x + 16, y + 18, str(n), 11, "#FFFFFF", 800, "middle")
    t(x + 32, y + 19, title, 13.5, "#FFFFFF", 700)
    for i, s in enumerate(lines):
        t(x + BW / 2, y + HEAD + 20 + i * 17, s, 11.8, "#24292F", 400, "middle")
    out.append(f'<line x1="{x + 12}" y1="{y + BH - 22}" x2="{x + BW - 12}" y2="{y + BH - 22}" stroke="#D8DEE4" stroke-width="1"/>')
    t(x + BW / 2, y + BH - 8, code, 10.5, "#57606A", 500, "middle", mono=True)


def arrow(d, color=GREY, dash=False, width=2.2):
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" '
               f'{"stroke-dasharray=\"5 4\"" if dash else ""} marker-end="url(#m{color[1:]})"/>')


def lane(y, h, color, label, sub):
    out.append(f'<rect x="20" y="{y}" width="960" height="{h}" rx="14" fill="{TINT[color]}"/>')
    out.append(f'<rect x="20" y="{y}" width="6" height="{h}" rx="3" fill="{color}"/>')
    wid = 13 + 8.2 * len(label)
    out.append(f'<rect x="36" y="{y + 12}" width="{wid}" height="26" rx="13" fill="{color}"/>')
    t(36 + wid / 2, y + 30, label, 12.5, "#FFFFFF", 800, "middle", extra='letter-spacing=".8"')
    t(36 + wid + 12, y + 30, sub, 12.5, "#424A53", 500)


# ---------- lane 1: train
lane(16, 180, BLUE, "1 · TRAIN", "monthly · one model per drive model · only data from before the month")
Y1 = 60
for i, (title, lines, code) in enumerate([
        ("SMART logs", ["716 days, 8.7 GB zipped", "475K drives, 6 models", "streamed to Parquet"], "src/load.py"),
        ("Labels", ["fails within 30 days = 1", "rows after failure dropped", "unknown future dropped"], "src/label.py"),
        ("Features", ["raw + normalised SMART", "1 / 7 / 30-day changes", "largest 1-day jump in 7"], "src/features.py"),
        ("WEFR selection", ["Pearson, Spearman,", "RF and XGBoost ranks", "combined → top 30"], "src/feature_select.py"),
        ("Random Forest", ["100 trees, depth 13", "healthy rows 10 : 1", "threshold from validation"], "models/<month>/*.joblib")]):
    box(COL[i], Y1, BLUE, i + 1, title, lines, code)
    if i:
        arrow(f"M{COL[i] - 18} {Y1 + BH / 2 + 6} H{COL[i] - 3}", BLUE)

# hand-over: model -> scoring
arrow(f"M{COL[4] + BW / 2} {Y1 + BH} V204 H10 V{252 + BH / 2 + 6} H{COL[0] - 3}", BLUE)
t(500, 200, "trained model, applied to every drive every day", 11.5, BLUE, 600, "middle")

# legend: what the header colours mean
lx = 600
for color, name in ((BLUE, "code"), (VIOLET, "LLM"), (RED, "checker"), (GREEN, "output"), (TEAL, "daily pipeline")):
    out.append(f'<rect x="{lx}" y="33" width="12" height="12" rx="3" fill="{color}"/>')
    t(lx + 17, 43, name, 11.5, "#424A53", 600)
    lx += 30 + 7 * len(name)

# ---------- lane 2: score and report
lane(212, 184, TEAL, "2 · SCORE & REPORT", "daily · every fact time-locked to the report day")
Y2 = 256
box(COL[0], Y2, TEAL, 6, "Fleet scoring", ["~400K drives in ~5 min", "ALARM and WATCH levels", "SHAP top reasons"], "run.py · src/score.py")
box(COL[1], Y2, GREEN, 7, "Monthly report", ["work list of flagged drives", "every alert checked", "against failure tickets"], "alerts.csv · report.html", "OUTPUT")
box(COL[2], Y2, TEAL, 8, "Daily status", ["new vs ongoing alarms", "bad-block pattern", "record of similar alarms"], "src/daily.py")
box(COL[3], Y2, TEAL, 9, "Visual evidence", ["vs similar-age drives", "vs own history and fleet", "trends marked in red"], "data.json", "")
arrow(f"M{COL[1] - 18} {Y2 + BH / 2 + 6} H{COL[1] - 3}", TEAL)
arrow(f"M{COL[0] + BW / 2} {Y2 + BH} V384 H{COL[2] + BW / 2} V{Y2 + BH + 3}", TEAL)
t(COL[1] + BW / 2, 380, "each day: new alarms", 11.5, TEAL, 600, "middle")
arrow(f"M{COL[3] - 18} {Y2 + BH / 2 + 6} H{COL[3] - 3}", TEAL)
out.append(f'<rect x="{COL[4]}" y="{Y2 + 6}" width="{BW}" height="{BH - 12}" rx="10" fill="none" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="4 4"/>')
t(COL[4] + BW / 2, Y2 + 42, "the agent reads", 12, TEAL, 600, "middle")
t(COL[4] + BW / 2, Y2 + 60, "this day's evidence", 12, TEAL, 600, "middle")
t(COL[4] + BW / 2, Y2 + 78, "and nothing after it", 12, TEAL, 600, "middle")

# hand-over: evidence -> agent
arrow(f"M{COL[3] + BW / 2} {Y2 + BH} V408 H10 V{462 + BH / 2 + 6} H{COL[0] - 3}", TEAL)

# ---------- lane 3: report agent
lane(412, 262, VIOLET, "3 · REPORT AGENT", "daily · one model call · code decides, the LLM explains")
Y3 = 462
box(COL[0], Y3, BLUE, 10, "Facts", ["day_facts, drive_facts", "how_rare, own_history", "red_mark, rate_change"], "evidence ids e1, e2 …", "CODE")
box(COL[1], Y3, BLUE, 11, "Suggestion rule", ["check first: jump, strong", "record, a sign others lack", "check today · watch · none"], "summary.suggest", "CODE")
box(COL[2], Y3, VIOLET, 12, "Writer", ["DeepSeek, one call a day", "one line per drive", "numbers only as citations"], "{e7.typical_high}", "LLM")
box(COL[3], Y3, RED, 13, "Checker", ["typed numbers, other drives", "cause or probability words", "bad dates, repeats, gaps"], "summary.check", "CODE")
box(COL[4], Y3, GREEN, 14, "Daily report", ["bottom line first", "drives to check, why", "evidence below"], "report.html", "OUTPUT")
for i in (1, 2, 3):
    arrow(f"M{COL[i] - 18} {Y3 + BH / 2 + 6} H{COL[i] - 3}", VIOLET)
arrow(f"M{COL[4] - 18} {Y3 + BH / 2 + 6} H{COL[4] - 3}", GREEN)
arrow(f"M{COL[3] + 40} {Y3} C{COL[3] + 40} {Y3 - 26} {COL[2] + BW - 40} {Y3 - 26} {COL[2] + BW - 40} {Y3 - 3}", RED, dash=True, width=1.8)
t(COL[3] + 54, Y3 - 14, "refused: problems sent back · max 3 drafts", 11.5, RED, 600)

# fallback
FX, FY = COL[3], 604
out.append(f'<rect x="{FX}" y="{FY}" width="{BW}" height="50" rx="10" fill="#FFFFFF" stroke="{GREY}" stroke-width="1.4" stroke-dasharray="5 4"/>')
t(FX + BW / 2, FY + 21, "Fixed template", 13, "#24292F", 700, "middle")
t(FX + BW / 2, FY + 38, "writes the lines instead", 11.5, "#57606A", 400, "middle")
arrow(f"M{FX + BW / 2} {Y3 + BH} V{FY - 3}", GREY, dash=True, width=1.8)
t(FX + BW / 2 + 8, FY - 10, "model fails or stays refused", 11, GREY, 600)
arrow(f"M{FX + BW} {FY + 25} H{COL[4] + BW / 2} V{Y3 + BH + 3}", GREY, dash=True, width=1.8)
out.append(f'<rect x="{COL[0]}" y="{FY}" width="{2 * BW + 20}" height="50" rx="10" fill="#FFFFFF" stroke="{VIOLET}" stroke-width="1.2"/>')
t(COL[0] + 14, FY + 21, "The LLM never chooses a suggestion and never types a number:", 11.5, "#24292F", 600)
t(COL[0] + 14, FY + 38, "code fills every citation, so every number comes from the data.", 11.5, "#424A53", 400)

# ---------- verification panel
PX, PW = 1000, 224
out.append(f'<rect x="{PX}" y="16" width="{PW}" height="658" rx="14" fill="#0D1B2A"/>')
t(PX + 18, 38, "VERIFICATION", 13, "#FFFFFF", 800, extra='letter-spacing="1.2"')
t(PX + 18, 55, "what each lane has proven", 11.5, "#8FA3B8")
for y, color, label, big, lines in (
        (Y1, BLUE, "LEAK-FREE TRAINING", "261 tests", ["time-based splits,", "30-day purge gaps"]),
        (Y2, TEAL, "EXACT BACKFILL · MB1", "73% / 32%", ["precision / recall", "paper 75 / 34 · lead ~1 day"]),
        (Y3, VIOLET, "REPORT CHECKS · 24 DAYS", "0 wrong", ["of 236 numbers recomputed", "414 / 414 planted errors refused"])):
    cy = y + 6
    out.append(f'<rect x="{PX + 12}" y="{cy}" width="{PW - 24}" height="{BH - 6}" rx="10" fill="#13263D" stroke="{color}" stroke-width="1.4"/>')
    out.append(f'<rect x="{PX + 12}" y="{cy}" width="5" height="{BH - 6}" rx="2.5" fill="{color}"/>')
    t(PX + 28, cy + 22, label, 10, "#9DB3CC", 800, extra='letter-spacing=".8"')
    out.append(f'<circle cx="{PX + PW - 30}" cy="{cy + 18}" r="9" fill="#2DA44E"/>')
    out.append(f'<path d="M{PX + PW - 34} {cy + 18} l3 3 l6 -6" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    t(PX + 28, cy + 52, big, 24, "#FFFFFF", 800)
    for i, s in enumerate(lines):
        t(PX + 28, cy + 72 + i * 15, s, 11, "#C9D4E0")
    out.append(f'<path d="M980 {y + BH / 2 + 6} H{PX + 10}" stroke="{color}" stroke-width="1.6" stroke-dasharray="2 4" fill="none"/>')
t(PX + 18, 612, "NOT MEASURED YET", 10, "#F0B72F", 800, extra='letter-spacing=".8"')
t(PX + 18, 632, "usefulness to engineers:", 11.5, "#C9D4E0")
t(PX + 18, 648, "needs a pilot with real users", 11.5, "#C9D4E0")

markers = "".join(f'<marker id="m{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                  f'<path d="M0 0 L10 5 L0 10 z" fill="{c}"/></marker>' for c in (BLUE, TEAL, VIOLET, RED, GREEN, GREY))
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
       '<title>Architecture: 1 Train (monthly), 2 Score and report (daily), 3 Report agent (daily), and what each lane has proven</title>'
       f'<defs>{markers}<filter id="sh" x="-10%" y="-10%" width="120%" height="130%">'
       '<feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#1F2328" flood-opacity=".12"/></filter></defs>'
       f'<rect width="{W}" height="{H}" rx="16" fill="#FFFFFF"/>' + "\n".join(out) + "</svg>\n")
Path(__file__).with_name("architecture.svg").write_text(svg, encoding="utf-8")
print("wrote docs/architecture.svg")
