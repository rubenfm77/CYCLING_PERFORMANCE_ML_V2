# views/ruta.py — Ruta Minera 2027 build (Berga, Sat 2027-09-25, 154 km / 3.800 m+).
#
# Reads data/ruta_minera_2027_plan.csv — one row per prescribed date, written
# by the generator from the athlete's OWN 2021-12 + 2022 prescriptions:
# every planned load is COPIED from its source row (this page never computes
# or invents a number), his titles are adapted to the dashboard's categories
# (FONS AERÒBIC -> AEROBIC BASE, Fmax -> FATMAX, mFTP pace -> FTP, ...) with
# the original kept beside them, and the race row carries no load. Blocks:
# (1) header + counts; (2) phase bands with weekly planned TSS and n;
# (3) the full one-row-per-date table; (4) post to intervals.icu — the same
# explicit, confirmed, idempotent path as the Plan page (core.data.post_events).

from pathlib import Path

import pandas as pd
import streamlit as st

from core.components import (callout, dataframe, metric_card, page_header,
                             section)
from core.data import fetch_events_between, post_events
from core.theme import C

PLAN_PATH = (Path(__file__).resolve().parent.parent
             / "data" / "ruta_minera_2027_plan.csv")
RACE_DATE = "2027-09-25"
NEED = {"date", "weekday", "iso_week", "phase", "category", "original",
        "posted_name", "planned_tss", "planned_if", "dur_min", "source_date"}


def _load_plan() -> pd.DataFrame | None:
    """The plan table, or None when the file is missing or malformed —
    never an empty frame dressed up as a plan."""
    if not PLAN_PATH.exists():
        return None
    try:
        df = pd.read_csv(PLAN_PATH, encoding="utf-8")
    except Exception:                                            # noqa: BLE001
        return None
    if not NEED.issubset(df.columns):
        return None
    return df.sort_values("date").reset_index(drop=True)


def _desc(r) -> str:
    """The intervals.icu event description: our category, his title, the
    load copied from his own prescription."""
    if r["category"] == "RACE":
        return (f"RACE — {r['original']}\n"
                "A-race: Ruta Minera, Berga — 154 km / 3.800 m+ · "
                "no planned load (nothing to copy, nothing invented)")
    lines = [f"{r['category']} — {r['original']}"]
    if pd.notna(r.get("planned_tss")) and pd.notna(r.get("planned_if")):
        lines.append(f"Planned: {r['planned_tss']:.0f} TSS · "
                     f"IF {r['planned_if']:.3f} · ~{r['dur_min']:.0f} min")
    lines.append(f"{r['phase']} · source: your {r['source_date']} prescription")
    return "\n".join(lines)


def _band_lines(plan: pd.DataFrame) -> list:
    """One caption per phase: weeks, prescribed days, weekly planned TSS
    (median + range, n weeks) — association-style honesty with n attached."""
    out = []
    plan = plan.copy()
    plan["tss"] = pd.to_numeric(plan["planned_tss"], errors="coerce")
    wk = plan.groupby(["phase", "iso_week"], sort=False)["tss"].sum(min_count=1)
    for ph in plan["phase"].drop_duplicates():
        vals = [v for (p, _), v in wk.items() if p == ph and pd.notna(v)]
        n_rx = int((plan["phase"] == ph).sum())
        n_wk = int(plan.loc[plan["phase"] == ph, "iso_week"].nunique())
        if vals:
            s = pd.Series(vals)
            out.append(f"**{ph}** — {n_wk} weeks, {n_rx} prescribed days · "
                       f"weekly planned TSS median {s.median():.0f} "
                       f"(range {s.min():.0f}–{s.max():.0f}, n={len(vals)} "
                       f"weeks)")
        else:
            out.append(f"**{ph}** — {n_wk} weeks, {n_rx} prescribed days · "
                       "no planned load (race week)")
    return out


def render(head, ctx):
    plan = _load_plan()
    page_header(
        "⛰️", "Ruta Minera 2027",
        "Berga · Saturday 25 September 2027 · 154 km / 3.800 m+ · "
        "this season built from your own 2021-12 + 2022 prescriptions "
        "(n=154 source rows): same weekly rhythm, same sessions, same "
        "planned loads — adapted to the dashboard's categories.")
    if plan is None:
        callout("Plan file missing",
                "data/ruta_minera_2027_plan.csv is not on disk — run the "
                "generator (TEMP/build_ruta_plan_2027.py) first.",
                C["red"], icon="🚨")
        return

    race_left = (pd.Timestamp(RACE_DATE) - pd.Timestamp.now().normalize()).days
    n_weeks = int(plan["iso_week"].nunique())
    quality = plan["category"].isin(
        ["FTP", "VO2MAX", "BILLAT", "TORQUE", "SST", "FATMAX", "PIRAMIDAL",
         "SPRINTS", "Q-I INTERVALS"])
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Prescribed days", int(len(plan)),
                    delta=f"{n_weeks} weeks on the plan")
    with c2:
        metric_card("Quality days", int(quality.sum()),
                    delta=f"{(~quality).sum()} endurance / easy")
    with c3:
        metric_card("Race", RACE_DATE,
                    delta=f"in {race_left} days" if race_left >= 0
                    else "done — well ridden")
    with c4:
        metric_card("Source", "2021-12 + 2022",
                    delta="n=154 of your own prescriptions")

    st.caption(
        "Every planned load below is copied from your own prescription on "
        "the date in the last column — nothing is estimated. Weekly TSS "
        "bands are the sums of those copied loads, with n attached; they "
        "are what the plan says, not a prediction of what you will score."
    )

    section("🗓️ Phase bands")
    for line in _band_lines(plan):
        st.markdown(line)

    section("📋 Every prescribed day")
    st.caption(
        "One row per date. Category = the dashboard's taxonomy "
        "(your title adapted: FONS AERÒBIC → AEROBIC BASE, Fmax → FATMAX, "
        "mFTP pace → FTP, END+SPRINT → SPRINTS, ...); the original title "
        "stays beside it so nothing is lost."
    )
    show = plan[["date", "weekday", "phase", "category", "original",
                 "planned_tss", "planned_if", "dur_min",
                 "source_date"]].copy()
    show.columns = ["Date", "Day", "Phase", "Category", "Your title (2021/22)",
                    "Planned TSS", "IF", "Min", "Copied from"]
    dataframe(show, height=min(560, 60 + 30 * len(show)), hide_index=True)

    section("🚀 Post to intervals.icu")
    st.caption(
        "Writes each row above as a calendar event: name in the "
        "dashboard's category, description with your original title and "
        "the copied load. Days your calendar already plans are skipped, "
        "never overwritten; posting twice never doubles a day."
    )
    _ack = st.checkbox(
        f"Post all {len(plan)} prescribed days (to {RACE_DATE}) to my "
        "intervals.icu calendar",
        key="ruta_post_ack")
    if st.button(f"📅 Post {len(plan)} workouts to intervals.icu",
                 disabled=not _ack, key="ruta_post_btn"):
        sessions = []
        for _, r in plan.iterrows():
            sess = {"date": str(r["date"]), "title": str(r["posted_name"]),
                    "text": _desc(r)}
            if r["category"] == "RACE":
                sess["event_category"] = "RACE_A"
            sessions.append(sess)
        res = post_events(sessions)
        done = sum(1 for x in res if x["ok"])
        skip = sum(1 for x in res if not x["ok"] and "skipped" in x["detail"])
        fail = len(res) - done - skip
        for x in res:
            mark = ("✅" if x["ok"]
                    else "⏭️" if "skipped" in x["detail"] else "❌")
            st.caption(f"{mark} · {x['date']} — {x['name']}: {x['detail']}")
        if fail:
            callout("Posting incomplete",
                    f"{done} posted, {skip} skipped (already planned), "
                    f"{fail} failed. Failed days are NOT on the calendar — "
                    "click again; posted days are skipped, never doubled.",
                    C["red"], icon="❌")
        else:
            callout("Posted to intervals.icu",
                    f"{done} day(s) on your calendar"
                    + (f" ({skip} skipped: already planned)" if skip else "")
                    + f", through {RACE_DATE}.",
                    C["green"], icon="✅")
        fetch_events_between.clear()
