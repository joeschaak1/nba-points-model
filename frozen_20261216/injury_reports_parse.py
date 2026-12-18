"""Parse the official NBA injury-report PDFs collected by injury_reports_collect.py.

Words are assigned to columns by the x position of the header labels (works for the 2018-19 layout
with Category/Previous Status columns, the 2021+ layout, and the 2025-26 layout without spaces).
Each player row is the line that holds a player name; Game Date / Game Time / Matchup / Team carry
forward from the last line that had them (also across pages).

    python injury_reports_parse.py           # all PDFs -> data/v2/injury_reports.parquet
    python injury_reports_parse.py FILE.pdf  # print one report (debugging)

Output columns: file, report_ts (ET, from the header), game_date, game_time (ET, '07:30'), matchup,
team_text, player_text, status (Out/Doubtful/Questionable/Probable/Available), reason_text.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pdfplumber

SRC = Path("data/v2/injury_pdf")
OUT = Path("data/v2/injury_reports.parquet")
STATUS = {"Out", "Doubtful", "Questionable", "Probable", "Available"}
# header label -> column key; labels may appear with or without spaces
HEAD = [("gamedate", "date"), ("gametime", "time"), ("matchup", "matchup"), ("team", "team"),
        ("playername", "player"), ("category", "category"), ("reason", "reason"),
        ("currentstatus", "status"), ("previousstatus", "prev")]


def lines_of(page, tol=2.5):
    words = page.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False)
    words.sort(key=lambda w: (round(w["top"]), w["x0"]))
    lines, cur, top = [], [], None
    for w in words:
        if top is None or abs(w["top"] - top) <= tol:
            cur.append(w)
            top = w["top"] if top is None else top
        else:
            lines.append(cur)
            cur, top = [w], w["top"]
    if cur:
        lines.append(cur)
    return lines


def header_cols(lines):
    """Find the header line; return (index, [(x0, key)]) sorted by x."""
    for i, ln in enumerate(lines):
        txt = "".join(w["text"] for w in ln).lower()
        if "matchup" in txt and "player" in txt:
            # Merge words into labels by scanning for known labels in order.
            cols, j = [], 0
            toks = [(w["text"].lower(), w["x0"]) for w in ln]
            while j < len(toks):
                for k in (2, 1):
                    lab = "".join(t for t, _ in toks[j:j + k])
                    hit = [key for h, key in HEAD if h == lab]
                    if hit:
                        cols.append((toks[j][1], hit[0]))
                        j += k
                        break
                else:
                    j += 1
            return i, sorted(cols)
    return None, None


def parse_pdf(path):
    rows, ctx, report_ts, cols = [], {"date": None, "time": None, "matchup": None, "team": None}, None, None
    try:
        pdf = pdfplumber.open(path)
    except Exception as e:                                         # corrupt file
        return [{"file": Path(path).name, "error": str(e)}]
    with pdf:
        for page in pdf.pages:
            lines = lines_of(page)
            if report_ts is None:
                for ln in lines[:3]:
                    t = " ".join(w["text"] for w in ln)
                    m = re.search(r"(\d{2}/\d{2}/\d{2})\s*(\d{2}:\d{2})\s*([AP]M)", t)
                    if m:
                        report_ts = pd.to_datetime(f"{m[1]} {m[2]} {m[3]}", format="%m/%d/%y %I:%M %p")
                        break
            hi, c = header_cols(lines)
            if c:
                cols, start = c, hi + 1
            else:
                start = 0
            if not cols:
                continue
            xs = [x for x, _ in cols]

            def col(w):
                k = 0
                for j, x in enumerate(xs):
                    if w["x0"] >= x - 3:
                        k = j
                return cols[k][1]

            for ln in lines[start:]:
                cell = {}
                for w in ln:
                    cell.setdefault(col(w), []).append(w["text"])
                cell = {k: " ".join(v) for k, v in cell.items()}
                txt = " ".join(w["text"] for w in ln)
                if txt.startswith("Page") or txt.startswith("Injury Report") or "Injury Report:" in txt:
                    continue
                if "date" in cell and re.match(r"\d{2}/\d{2}/\d{4}", cell["date"]):
                    ctx["date"] = cell["date"][:10]
                if "time" in cell and re.search(r"\d{2}:\d{2}", cell["time"]):
                    ctx["time"] = re.search(r"\d{2}:\d{2}", cell["time"])[0]
                if "matchup" in cell and "@" in cell["matchup"]:
                    ctx["matchup"] = cell["matchup"].split()[0]
                    ctx["team"] = None
                pl = cell.get("player", "")
                if "team" in cell:
                    tt = cell["team"]
                    if pl and "," in pl:                            # a new team starts on a player line
                        ctx["team"] = tt
                    elif rows and rows[-1]["team_text"] == ctx["team"] and ctx["team"]:
                        ctx["team"] = ctx["team"] + " " + tt        # wrapped team name
                        for r in rows[::-1]:
                            if r["matchup"] != ctx["matchup"] or not r["team_text"].startswith(ctx["team"].rsplit(" ", 1)[0]):
                                break
                            r["team_text"] = ctx["team"]
                    else:
                        ctx["team"] = tt
                st = cell.get("status", "").split()
                st = st[0] if st else ""
                if pl and "," in pl and st in STATUS:
                    rows.append({"file": Path(path).name, "report_ts": report_ts, "game_date": ctx["date"],
                                 "game_time": ctx["time"], "matchup": ctx["matchup"], "team_text": ctx["team"] or "",
                                 "player_text": pl, "status": st,
                                 "reason_text": " ".join(cell.get(k, "") for k in ("category", "reason")).strip()})
    return rows


def main():
    files = sorted(str(p) for p in SRC.glob("*.pdf"))
    with ProcessPoolExecutor(6) as ex:
        out = [r for rs in ex.map(parse_pdf, files, chunksize=8) for r in rs]
    df = pd.DataFrame(out)
    if "error" in df:
        bad = df[df["error"].notna()]
        print(f"{len(bad)} unreadable files: {bad.file.tolist()[:10]}")
        df = df[df["error"].isna()].drop(columns="error")
    df["game_date"] = pd.to_datetime(df["game_date"], format="%m/%d/%Y")
    df.attrs = {}
    df.to_parquet(OUT, index=False)
    per = df.groupby("file").size()
    print(f"{len(files)} files, {len(df):,} rows, rows per file median {per.median():.0f} "
          f"(min {per.min()}), files with no rows {len(files) - len(per)}")
    print(df["status"].value_counts().to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_colwidth", 40)
        print(pd.DataFrame(parse_pdf(sys.argv[1])).drop(columns="file"))
    else:
        main()
