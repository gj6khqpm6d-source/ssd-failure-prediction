"""Turn an SVG chart into a PNG exactly as the engineer will see it, so the agent can look at its own picture.

Uses an installed Edge or Chrome without opening a window; returns None when neither is found."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "visual_report.html"
BROWSERS = [Path(os.environ.get(v, "")) / p for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
            for p in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]


def report_css() -> str:
    """The report's own style, so the picture has the same colours."""
    return re.search(r"<style>(.*?)</style>", PAGE.read_text(encoding="utf-8"), re.S).group(1)


def shoot(html: str, width: int, height: int) -> bytes | None:
    exe = next((b for b in BROWSERS if b.is_file()), None)
    if exe is None:
        return None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        page, png = Path(t) / "p.html", Path(t) / "p.png"
        page.write_text(html, encoding="utf-8")
        subprocess.run([str(exe), "--headless=new", "--disable-gpu", f"--user-data-dir={t}/u", f"--window-size={width},{height}", "--hide-scrollbars",
                        f"--screenshot={png}", page.as_uri()], capture_output=True, timeout=60, check=False)
        return png.read_bytes() if png.exists() else None


def snapshot_items(folder: Path, items: list[dict]) -> bytes | None:
    """The real report page, showing only the added items, exactly as the engineer will see them."""
    import json
    data = json.loads((folder / "data.json").read_text(encoding="utf-8"))
    text = json.dumps({**data, "notes": data["auto"], "notes_by": "automatic", "additions": items}, allow_nan=False).replace("</", "<\\/")
    only = ('document.querySelectorAll("main>*").forEach(e=>{if(!e.querySelector(".add")&&e.tagName!=="H1")e.remove()});'
            'document.querySelectorAll(".drv").forEach(e=>e.remove());})();</script></body>')
    html = PAGE.read_text(encoding="utf-8").replace("__DATA__", text).replace("})();</script></body>", only)
    return shoot(html, 1180, 420 + 420 * len(items))


def snapshot(svg: str, width: int = 940) -> bytes | None:
    h = int(float(re.search(r'viewBox="0 0 \d+ (\d+)', svg).group(1)) * width / 900) + 30
    return shoot(f'<meta charset="utf-8"><style>{report_css()}</style><body style="background:var(--card)">{svg}', width, h)
