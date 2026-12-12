"""Build data/race_plan_2027.csv — the 2027 race build
(2027-09-25, Berga, 154 km / 3.800 m+) generated from the athlete's OWN
2021-12 + 2022 prescriptions (Title + WorkoutDay rows, n=154).

Structure — every planned load is COPIED from the source row, never
invented; only the race row carries no load:
  REBUILD  2026-W50..W53  <- Dec-2021 weeks W48..W51 (weekday-aligned)
  REPLAY   2027-W01..W33  <- 2022 rows of the SAME ISO week, same weekday
  SHARPEN  2027-W34..W37  <- 2022-W37, W41, W42, W43 (autumn sharpening)
  RACE WK  2027-W38       <- 2022-W38 (light) + the race row
Skipped: 2022-W34 (France trip), 2022-W35..W36 (no prescriptions),
2022-W44+ (post-season, after the 2027 race date), 2022-01-01 (sits in
2021-W52; the rebuild week already covers those dates).

Taxonomy: his titles -> OUR categories; posted_name must resolve through
core.data._label_from_description to the same category (asserted).
Run:  python build_race_plan_2027.py   (from the repo root)
"""
import os
import re
import sys
from collections import defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(ROOT, "data", "race_plan_2027.csv")
RACE = pd.Timestamp("2027-09-25")

sys.path.insert(0, ROOT)
os.chdir(ROOT)
from core.data import _label_from_description  # noqa: E402
from ml.coach_watts import parse as coach_parse  # noqa: E402

# ── his taxonomy -> our categories + chain-safe display names ───────────
# Name rule: our category leads, no LONGER known token may appear later in
# the name (the chain resolves longest-token-first), meaning preserved.
MAP = {
    'FONS AERÒBIC (3x30"MÀX 2ª+3ªhora)': ("AEROBIC BASE", 'AEROBIC BASE (FONS 3X30"MÀX 2ª+3ªHORA)'),
    'FONS AERÒBIC (3x30"MÀX 2ªhora)': ("AEROBIC BASE", 'AEROBIC BASE (FONS 3X30"MÀX 2ªHORA)'),
    'FONS AERÒBIC (3x30"MÀX 2ª+3ª+4ªhora)': ("AEROBIC BASE", 'AEROBIC BASE (FONS 3X30"MÀX 2ª+3ª+4ªHORA)'),
    "Cycling": ("AEROBIC BASE", "AEROBIC BASE (EASY)"),
    "Fmax (STOMPS)+ Q-I intervals.": ("FATMAX", "FATMAX (STOMPS) + Q-I REPS"),
    "Fat max intervals (50g/h)": ("FATMAX", "FATMAX INTERVALS (50G/H)"),
    "Torque Q-II (40-50rpm)": ("TORQUE", "TORQUE Q-II (40-50RPM)"),
    "Torque (Q-II+Q-III)": ("TORQUE", "TORQUE (Q-II+Q-III)"),
    "END (med-carb,40g/h)": ("END", "END (MED-CARB 40G/H)"),
    "END (med-carb,30g/h)": ("END", "END (MED-CARB 30G/H)"),
    "END+SPRINT (40-50g/h)": ("SPRINTS", "SPRINTS + END (40-50G/H)"),
    'END+"Winfield-Almquist" SPRINTS (60g/h)': ("SPRINTS", "SPRINTS + END (WINFIELD-ALMQUIST 60G/H)"),
    "SORTIDA EN GRUP": ("END", "END (SORTIDA EN GRUP)"),
    "SORTIDA EN GRUP (50g/h)": ("END", "END (SORTIDA EN GRUP 50G/H)"),
    "SST (2x15')": ("SST", "SST (2X15')"),
    "SST (2x20')": ("SST", "SST (2X20')"),
    "SST (3x12')": ("SST", "SST (3X12')"),
    "SST (3x15')": ("SST", "SST (3X15')"),
    "SST (3x20')": ("SST", "SST (3X20')"),
    "SST (4x12')": ("SST", "SST (4X12')"),
    "SST+stamina (50'TIZ)": ("SST", "SST STAMINA (50'TIZ)"),
    "SST+stamina (60'TIZ)": ("SST", "SST STAMINA (60'TIZ)"),
    "Tempo climbs + stamina (post-2000KJ) 5'6% PÈRDUA": ("TEMPO", "TEMPO CLIMBS + STAMINA (POST-2000KJ)"),
    "Tempo climbs + stamina (post-2000KJ)": ("TEMPO", "TEMPO CLIMBS + STAMINA (POST-2000KJ)"),
    "Tempo climbs + stamina (post-2500KJ)": ("TEMPO", "TEMPO CLIMBS + STAMINA (POST-2500KJ)"),
    "Tempo climbs + stamina (post-1500KJ)": ("TEMPO", "TEMPO CLIMBS + STAMINA (POST-1500KJ)"),
    "TEMPO VARIABLE (50-75g/h)": ("TEMPO", "TEMPO VARIABLE (50-75G/H)"),
    "Tempo fraccionat (4+1)": ("TEMPO", "TEMPO FRACCIONAT (4+1)"),
    "FTP EXT+BILLAT": ("FTP", "FTP EXT + 30/30"),
    "FTP EXT+VO2MÀX": ("FTP", "FTP EXT + VO2 BLOCKS"),
    "FTP EXT+FTP INT": ("FTP", "FTP EXT + FTP INT"),
    "FTP EXT+ BURST": ("FTP", "FTP EXT + BURSTS"),
    "FTP/CP+stamina (30'TIZ)": ("FTP", "FTP/CP STAMINA (30'TIZ)"),
    "FTP/CP+stamina (40'TIZ)": ("FTP", "FTP/CP STAMINA (40'TIZ)"),
    "FTP/CP+stamina (45'TIZ)": ("FTP", "FTP/CP STAMINA (45'TIZ)"),
    "FTP/CP+stamina (48'TIZ)": ("FTP", "FTP/CP STAMINA (48'TIZ)"),
    "mFTP pace (24'TIZ)": ("FTP", "FTP PACE (24'TIZ)"),
    "mFTP pace (32'TIZ)": ("FTP", "FTP PACE (32'TIZ)"),
    "mFTP pace (40'TIZ)": ("FTP", "FTP PACE (40'TIZ)"),
    "FRC INT": ("FTP", "FTP FRC INT"),
    "FTP/FRC+FTP INT (80-100G/H)": ("FTP", "FTP + FRC INT (80-100G/H)"),
    "FTP/FRC (80-100G/H)": ("FTP", "FTP FRC (80-100G/H)"),
    "FTP EXT+FTP INT": ("FTP", "FTP EXT + FTP INT"),
    "FTP fraccionat (2+1)": ("FTP", "FTP FRACCIONAT (2+1)"),
    "Q-I intervals.": ("Q-I INTERVALS", "Q-I INTERVALS"),
    "Billat 30-30.": ("BILLAT", "BILLAT 30-30"),
    "BILLAT 30-60(80-100G/H)": ("BILLAT", "BILLAT 30-60 (80-100G/H)"),
    "BILLAT+FTP/FRC (80-100G/H)": ("BILLAT", "BILLAT + FTP/FRC (80-100G/H)"),
    "PIRAMIDAL DESCENDENT (Ae)": ("PIRAMIDAL", "PIRAMIDAL DESCENDENT (AE)"),
    "PIRAMIDAL DESCENDENT (2x20')": ("PIRAMIDAL", "PIRAMIDAL DESCENDENT (2X20')"),
    "PIRAMIDAL DESCENDENT X3": ("PIRAMIDAL", "PIRAMIDAL DESCENDENT X3"),
    "PROGRESSIU (100%)": ("FTP", "FTP PROGRESSIU (100%)"),
    "PROGRESSIU (105%)": ("FTP", "FTP PROGRESSIU (105%)"),
    "PROGRESSIU VARIABLE": ("FTP", "FTP PROGRESSIU VARIABLE"),
    "REC": ("REC", "REC"),
}

PHASES = [  # (label, first iso week of 2027, last iso week; 2026 = REBUILD)
    ("BASE", 1, 5), ("BUILD", 6, 22), ("SPECIFIC", 23, 27),
    ("UNLOAD", 28, 31), ("RAMP", 32, 33), ("SHARPEN", 34, 37),
    ("RACE WEEK", 38, 38),
]
RUNIN = {34: 37, 35: 41, 36: 42, 37: 43, 38: 38}  # target wk <- 2022 wk


def phase_of(iy: int, iw: int) -> str:
    if iy == 2026:
        return "REBUILD"
    for lab, a, b in PHASES:
        if a <= iw <= b:
            return lab
    return "AFTER"


# ── source prescriptions ────────────────────────────────────────────────
cols = ["date", "Title", "tss", "if_score", "duration_secs",
        "WorkoutDescription"]
df = pd.read_csv(os.path.join(ROOT, "data", "combined_training_data.csv"),
                 low_memory=False, usecols=lambda c: c in set(cols))
df["date"] = pd.to_datetime(df["date"], errors="coerce")
src = df[(df["date"] >= "2021-12-01") & (df["date"] <= "2022-12-31")]
src = src[src["Title"].notna()].copy()
# The file carries 3 exactly-doubled prescription rows (2022-06-09 etc.);
# one row per date — keep the first copy.
src = src.drop_duplicates(subset=["date", "Title"], keep="first").copy()
src["tss"] = pd.to_numeric(src["tss"], errors="coerce")
src["if_score"] = pd.to_numeric(src["if_score"], errors="coerce")
src["iso_year"] = src["date"].dt.isocalendar()["year"].astype(int)
src["iso_week"] = src["date"].dt.isocalendar()["week"].astype(int)
assert src["tss"].notna().all() and src["if_score"].notna().all(), \
    "a prescription row is missing its planned load"

# ── assemble target rows ────────────────────────────────────────────────
rows = []


def add_row(src_row, tgt_date, phase):
    title = str(src_row["Title"])
    if title not in MAP:
        raise KeyError(f"unmapped prescription title: {title!r}")
    cat, disp = MAP[title]
    tss, iff = float(src_row["tss"]), float(src_row["if_score"])
    rows.append({
        "date": tgt_date, "phase": phase, "category": cat,
        "original": title, "posted_name": disp,
        "planned_tss": tss, "planned_if": iff,
        "dur_min": round(0.6 * tss / (iff * iff), 1),
        "source_date": src_row["date"].strftime("%Y-%m-%d"),
    })


# 1) REBUILD <- Dec-2021 weeks 48..51 -> 2026-W50..W53 (weekday-aligned)
dec = src[src["date"] <= "2021-12-31"]
byw = defaultdict(list)
for _, r in dec.iterrows():
    byw[int(r["iso_week"])].append(r)
assert sorted(byw) == [48, 49, 50, 51], sorted(byw)
for sw, tw in zip(sorted(byw), [50, 51, 52, 53]):
    mon_src = pd.Timestamp.fromisocalendar(2021, sw, 1)
    mon_tgt = pd.Timestamp.fromisocalendar(2026, tw, 1)
    for r in byw[sw]:
        off = (r["date"] - mon_src).days
        add_row(r, mon_tgt + pd.Timedelta(days=off), "REBUILD")

# 2) REPLAY 2022-W01..W33 -> 2027 same week + weekday
rep = src[(src["iso_year"] == 2022) & (src["iso_week"] <= 33)]
for _, r in rep.iterrows():
    tgt = pd.Timestamp.fromisocalendar(2027, int(r["iso_week"]),
                                       int(r["date"].dayofweek) + 1)
    add_row(r, tgt, phase_of(2027, int(r["iso_week"])))

# 3) SHARPEN + RACE WEEK <- 2022-W37/41/42/43 + W38
for tw, sw in RUNIN.items():
    sub = src[(src["iso_year"] == 2022) & (src["iso_week"] == sw)]
    assert len(sub) > 0, f"source week 2022-W{sw} empty"
    for _, r in sub.iterrows():
        tgt = pd.Timestamp.fromisocalendar(2027, tw, int(r["date"].dayofweek) + 1)
        add_row(r, tgt, phase_of(2027, tw))

# 4) the race itself (no planned load — nothing to copy, nothing to invent)
race_wk = pd.Timestamp.fromisocalendar(2027, 38, 1)
race_date = race_wk + pd.Timedelta(days=5)
assert race_date == RACE, f"race week lands on {race_date.date()}, not 2027-09-25"
rows.append({
    "date": race_date, "phase": "RACE WEEK", "category": "RACE",
    "original": "",   # no source prescription: nothing copied, nothing invented
    "posted_name": "RACE (154KM/3800M+)",
    "planned_tss": None, "planned_if": None, "dur_min": None,
    "source_date": "",
})

plan = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
plan.insert(1, "weekday", pd.to_datetime(plan["date"]).dt.day_name())
iso = pd.to_datetime(plan["date"]).dt.isocalendar()
plan.insert(2, "iso_week",
            iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2))

# ── intervals.icu paste block: watts steps + the coach's own prose ──────
# The steps are what Wahoo parses (watts only, no cadence). The coach's
# prose (nutrition, HR cap, purpose) rides along underneath — the athlete
# chose to keep it visible on the device (2026-12-08).
_desc = {(r["date"].strftime("%Y-%m-%d"), str(r["Title"])): r
         for _, r in src.iterrows()}


def build_paste(row) -> str:
    if row["category"] == "RACE":
        return ""
    s = _desc.get((row["source_date"], row["original"]))
    if s is None or pd.isna(s.get("WorkoutDescription")):
        return ""
    out = coach_parse(str(s["WorkoutDescription"]))
    if out["residue"]:
        raise SystemExit(f"residue on {row['date']}: {out['residue']}")
    lines = list(out["steps"])
    if out["notes"]:
        if lines and lines[-1] != "":
            lines.append("")
        lines.append("")
        lines.extend(out["notes"])
    # Add 150w watts to bare 4m30s recovery periods (user-agreed value:
    # de 4m30s es temps de recuperació, cal aggiar ~150w). Repeats are now
    # expanded by the renderer, so every rep's recovery line is patched.
    for i, line in enumerate(lines):
        if re.match(r'^- ?4m30s ?$', line) or re.match(r'^- ?4m30s  ?$', line):
            lines[i] = "- 4m30s 150w"
    # 20-minute reps: the athlete's current 20-min capacity is 210-220 W
    # (2026-12-13: "now... 210-220 if lucky"), so anything the coach wrote
    # above that is brought to 215 W; endurance blocks (<=160 W) untouched.
    for i, line in enumerate(lines):
        m20 = re.match(r'^-\s+20m\s+(\d+)(?:-(\d+))?w$', line)
        if m20:
            hi = int(m20.group(2) or m20.group(1))
            if hi > 220:
                lines[i] = "- 20m 215w"
    return "\n".join(lines).strip("\n")


plan["paste"] = [build_paste(r) for _, r in plan.iterrows()]

# ── verification ────────────────────────────────────────────────────────
errs = []
d = pd.to_datetime(plan["date"])
if d.duplicated().any():
    errs.append(f"duplicate dates: {list(d[d.duplicated(keep=False)])}")
if d.min() < pd.Timestamp("2026-12-07") or d.max() != RACE:
    errs.append(f"range {d.min().date()}..{d.max().date()} wrong")
if d.iloc[-1] != RACE or RACE.dayofweek != 5:
    errs.append("race is not the last row / not a Saturday")
# taxonomy chain: posted_name must resolve to its own category
for _, r in plan.iterrows():
    got = _label_from_description(r["posted_name"])
    want = None if r["category"] == "RACE" else r["category"]
    if got != want:
        errs.append(f"chain mismatch: {r['posted_name']!r} -> {got}, "
                    f"want {want}")
# loads copied, not invented: every non-race row must match its source row
src_key = {(r["date"].strftime("%Y-%m-%d"), str(r["Title"])):
           (float(r["tss"]), float(r["if_score"]))
           for _, r in src.iterrows()}
for _, r in plan[plan["category"] != "RACE"].iterrows():
    k = (r["source_date"], r["original"])
    if k not in src_key:
        errs.append(f"no source for {k}")
        continue
    t0, i0 = src_key[k]
    if abs(t0 - r["planned_tss"]) > 1e-9 or abs(i0 - r["planned_if"]) > 1e-9:
        errs.append(f"load altered for {k}: {t0}/{i0} -> "
                    f"{r['planned_tss']}/{r['planned_if']}")
if errs:
    print("VERIFICATION FAILED:")
    for e in errs[:20]:
        print("  -", e)
    raise SystemExit(1)
print(f"VERIFICATION OK: {len(plan)} rows, one per date, "
      f"{d.min().date()} .. {d.max().date()}, chain + loads exact")

plan.to_csv(OUT_CSV, index=False, encoding="utf-8")
print(f"saved -> {OUT_CSV}")

# ── report ──────────────────────────────────────────────────────────────
print("\n--- taxonomy mapping actually used (our category <- his titles) ---")
seen = {}
for _, r in plan.iterrows():
    if r["category"] == "RACE":
        continue
    seen.setdefault(r["category"], set()).add(r["original"])
for cat in sorted(seen):
    print(f"  {cat}:")
    for t in sorted(seen[cat]):
        print(f"      <- {t}")

print("\n--- weekly planned TSS per phase (this plan) ---")
plan["tss"] = pd.to_numeric(plan["planned_tss"], errors="coerce")
wk = plan.groupby(["phase", "iso_week"], sort=False)["tss"].sum(min_count=1)
for ph in plan["phase"].unique():
    vals = [v for (p, _), v in wk.items() if p == ph and pd.notna(v)]
    n_rx = int((plan["phase"] == ph).sum())
    if vals:
        print(f"  {ph:11s} weeks={len(vals):2d} rx={n_rx:3d} "
              f"weekly TSS median={pd.Series(vals).median():4.0f} "
              f"range={min(vals):4.0f}..{max(vals):4.0f}")
    else:
        print(f"  {ph:11s} weeks= 0 rx={n_rx:3d}")

print("\n--- category counts ---")
for k, v in plan["category"].value_counts().items():
    print(f"  {k}: {v}")

print("\n--- first 3 weeks + race week ---")
show = plan[plan["iso_week"].isin(
    sorted(plan["iso_week"].unique())[:3] + ["2027-W38"])]
for _, r in show.iterrows():
    load = (f"{r['planned_tss']:5.0f} TSS IF {r['planned_if']:.3f}"
            if pd.notna(r["planned_tss"]) else "   — no load (race)")
    print(f"  {r['date'].date()} {r['weekday'][:3]} [{r['phase']:11s}] "
          f"{r['category']:13s} {load}  {r['posted_name']}")
