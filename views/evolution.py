# views/evolution.py — Evolution: one training type, year over year. (NEW FILE)
"""
Answers "did this training type change, and how does it compare with the
previous year?" WITHOUT ever mixing two training types or two duration classes
in the same number.

The page is built coverage-first. Before any chart is drawn it shows how many
sessions sit in every (duration class x year) cell and marks which cells clear
the floor, so a reader can see the shape of their own data and judge the chart
rather than being handed a confident line through two points.

Data source is ctx.df_all, deliberately. The sidebar range filter defaults to
"Last 6 months"; applying it here would delete 2019-2025 and leave a page whose
entire subject has been filtered away. The range is disclosed in the header
instead of being silently ignored.

The outcome side is stated as a wall, not a gap. Measured threshold watts
(18-25 min peak-meter windows) reach back to 2018-06 in the full history, but
only 2026 clears the comparable-year floors, so there is no year-over-year
watts comparison to make — this page says so with the counts that prove it,
rather than leaving the absence to be noticed.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.components import (callout, dataframe, legend, metric_card, page_header,
                             section, show)
from core.data import FTP_AUTO_MAX_S, FTP_AUTO_MIN_S
from core.interval_data import read_intervals
from core.theme import C, H_PAIR, H_STD, MAIN_TYPES, style_figure
from ml import interval_watts as iw
from ml import year_over_year as yoy
from views.intervals_view import _lane_legend
from views.interval_watts import prescribed_tab

# One colour per DURATION CLASS, fixed by position so the same class is the
# same colour on every chart on every type. Assigned by hand from the theme
# palette rather than generated, so it stays stable across sessions.
DUR_COLORS = {
    "under 45 min": C["yellow"],
    "45-90 min": C["teal"],
    "90-150 min": C["accent"],
    "150-240 min": C["purple"],
    "240+ min": C["orange"],
}


def _dur_color(dcls: str) -> str:
    return DUR_COLORS.get(dcls, C["muted"])


def _present(cells: pd.DataFrame) -> str:
    """One line per duration class: '·' when the cell exists but is too thin."""
    n = int(cells["n"]) if pd.notna(cells["n"]) else 0
    if bool(cells["drawable"]):
        return f"**{n}**"
    return f"·{n}" if n else "—"


def _slot_labels(days) -> list:
    """One x slot per BAR: its date, indexed when the day drew more than one.

    Two bars of the same day must sit side by side rather than on top of each
    other, and the axis may still only be a date or a year — so the second bar
    of 30 Sep 2026 reads "2026-09-30·2": the same date, marked as that day's
    second bar. The date underneath is never replaced by a length.
    """
    out, seen = [], {}
    for d in days:
        key = str(pd.Timestamp(d).date())
        n = seen.get(key, 0)
        seen[key] = n + 1
        out.append(key if n == 0 else f"{key}·{n + 1}")
    return out


def _day_figure(S: pd.DataFrame, tt: str, cls: str) -> go.Figure:
    """Bars of interval watts by day — watts and nominal length on every bar.

    Kept separate from the page so the labels and the axis floor can be
    asserted without a Streamlit session: everything a reader must not have to
    estimate from geometry is printed on the chart itself. The nominal length
    is the nearest 5 minutes; the exact length rides in the hover and the
    table, never rounded away.
    """
    # Equal-width slot per bar: on a true date axis a 7-day gap gets one thin
    # sliver and the eye can't read it. Every charted bar gets the same width,
    # in chronological order, with its date printed under it.
    x_slots = _slot_labels(S["day"])

    fig = go.Figure()
    pieces = [str(getattr(r, "pieces", "") or "") for r in S.itertuples()]
    who = [str(getattr(r, "source", "") or "") for r in S.itertuples()]
    fig.add_trace(go.Bar(
        x=x_slots, y=S["w"], name="Interval watts",
        marker_color=C["accent"], opacity=0.9,
        # Watts first (top line), nominal length under it: the reader tracks the
        # evolution off a printed number and still knows which work it was —
        # a 20:07 effort prints "20 min", a 24:47 "25 min". The EXACT length
        # stays in the hover and in the table under the chart, so nothing is
        # lost by the rounding.
        text=[f"{iw.fmt_watts(w)} W\n{iw.fmt_axis_dur(s)}"
              for w, s in zip(S["w"], S["secs"])],
        textposition="outside", textfont=dict(color=C["muted"], size=10),
        customdata=[[iw.fmt_rep(r.secs), iw.fmt_watts(r.w),
                     iw.fmt_rep(r.dur_s), w,
                     (p or "—")]
                    for r, w, p in zip(S.itertuples(), who, pieces)],
        hovertemplate="<b>%{x}</b><br>"
                      "interval %{customdata[1]} W over %{customdata[0]}<br>"
                      "session length %{customdata[2]}<br>"
                      "source %{customdata[3]}<br>"
                      "pieces %{customdata[4]}<extra></extra>",
    ))
    # Line showing average interval watts across days for comparison
    if len(S) > 0:
        mean_w = float(S["w"].mean())
        fig.add_trace(go.Scatter(
            x=x_slots, y=[mean_w] * len(S), mode="lines",
            name="Avg interval watts",
            line=dict(color=C["yellow"], width=2, dash="dot"),
            connectgaps=False,
            hovertemplate="<b>%{x}</b><br>"
                          f"avg interval watts {iw.fmt_watts(mean_w)} W<extra></extra>",
        ))

    # The day's OWN average, drawn as a line. Bars are read as comparisons, a
    # line is read as evolution — "what did 30 Sep and 22 Sep average, and
    # which way is it going" is a question bars answer badly. One point per
    # charted bar, averaged only inside this length class (a 7:30 rep never
    # meets a 20:00 one), and never merged into a bar: the bar stays the
    # effort actually ridden. Exact value of every point is printed in the
    # table under the chart, so nothing has to be taken off the geometry.
    day_avg = (pd.to_numeric(S["day_avg"], errors="coerce")
               if "day_avg" in getattr(S, "columns", []) else None)
    if day_avg is not None and day_avg.notna().any():
        fig.add_trace(go.Scatter(
            x=x_slots, y=day_avg, mode="lines+markers",
            name="Day average watts",
            line=dict(color=C["green"], width=2),
            marker=dict(size=7, color=C["green"]),
            connectgaps=False,
            hovertemplate="<b>%{x}</b><br>"
                          "day average %{y:.0f} W<extra></extra>",
        ))

    # Cut the axis just under the lowest bar: a zero baseline plus headroom
    # turns 211 -> 244 W into nine near-identical columns, which is exactly
    # when a reader stops seeing the evolution. The floor is printed in the
    # subtitle and the watts are printed on every bar, so the truncation
    # informs the eye instead of flattering the chart. Flat data is NOT zoomed
    # into: when the bars barely differ the axis stays wide and the numbers do
    # the talking.
    lo_w, hi_w = float(S["w"].min()), float(S["w"].max())
    span_w = hi_w - lo_w
    if span_w >= max(hi_w * 0.08, 5.0):
        y_min = max(0.0, lo_w - span_w * 0.30)
        y_max = hi_w + span_w * 0.45 + 8.0     # headroom for the outside label
    else:
        y_min = max(0.0, lo_w - max(hi_w * 0.12, 10.0))
        y_max = hi_w + max(hi_w * 0.12, 10.0) + 8.0

    style_figure(
        fig,
        f"{iw.series_name(tt, cls)} — interval watts by day"
        "<br><sup>one equal-width slot per charted bar, in date order; a day "
        "that rode two efforts of this class draws two bars, indexed under "
        "the same date. The label above each bar is that interval's watts and "
        "its nominal length — the nearest 5 minutes, so a 20:07 reads "
        "\"20 min\" and a 24:47 \"25 min\"; the exact length is in the hover "
        "and the table below. The green line is each day's OWN average watts for "
        "this class, drawn so the evolution can be read as a line rather than "
        "off bar heights. The dotted line is the average of the interval watts "
        "across the charted bars and is never averaged into the bars. The "
        "y-axis is cut just under "
        f"the lowest bar rather than starting at zero ({iw.fmt_watts(y_min)} W "
        "is the floor), so day-to-day differences stay visible — read the "
        "printed watts, not the ratio of two bar heights. Where two sessions "
        "share a day the harder one is shown; one session that made two "
        "efforts of this class shows both. Observed history, not a cause."
        "</sup>",
        H_STD,
    )
    _lane_legend(fig, [t.name for t in fig.data], min_w=430)
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(type="category", tickangle=-45, automargin=True)
    fig.update_yaxes(tickformat=",.0f", range=[y_min, y_max], autorange=False)
    fig._y_floor = y_min          # noqa: B010 — asserted by tests, not rendered
    return fig


def _interval_by_day(ctx):
    """Bars of INTERVAL watts by day, with the session average as a line.

    The interval is the subject. The bars are the watts of one sustained effort
    on one day; the line is the whole-session average for that same day and
    exists only so the two can be read against each other. The line is never
    averaged into a bar and never substituted for one.

    TWO sources, both long-effort readings, and neither is the auto-detected
    `interval_summary` (measured on this file, that reports what is UNUSUAL
    inside a ride — on a real interval session it fills with accelerations
    and rolling sections, not with the held 20-minute efforts):

      * the peak-meter reading (`icu_pm_ftp_watts` with its own
        `icu_pm_ftp_secs`), which has a reading on every FTP session of 2026
        and reports the length it was sustained over — one window per ride;
      * the detector's own fragments, put back together where that meter
        window vouches for the effort (`ml.interval_watts.rebuilt_efforts`).
        This is what puts the two intervals of 15 Sep 2026 on the chart (both
        rebuilt, 20:01 + 20:06) and both halves of 30 Sep (19:17 + 20:07):
        the segmenter cuts long efforts into pieces, and one meter window
        cannot show two efforts of the same length. A rebuilt run is filed
        in the class of its OWN length — under 22:00 is "10-20 min" — so a
        pair ridden as 2×20 never splits across two classes. Consumed
        fragments are not drawn again next to the run containing them, and
        where the same ride sits in the cache twice the coherent copy wins.
        Every bar's hover and the table's Source column say which source
        reported it.

    Because the length varies from 5 to 55 minutes across sessions, one type is
    NOT enough on its own: a 258 W effort over 8:00 and a 188 W effort over
    26:00 are not the same thing. So a length class is required too, and the
    watts plus the nominal length are written on every bar (exact in the
    hover and table), because the bar geometry alone cannot carry a
    211 -> 244 W difference the eye can trust.
    """
    df = ctx.df_all
    # The interval cache, read but never synced: this page does no network
    # work. Without it (or without the file) the chart falls back to the
    # meter's own windows, which is what it drew before the rebuild existed.
    try:
        iv = read_intervals("2019-01-01T00:00:00")
    except Exception:
        iv = None
    section("\U0001F3AF Intervals by day — watts of the interval")
    st.caption(
        "**One bar per effort: the watts of that interval.** A day that rode "
        "two intervals of this class draws two bars under the same date (the "
        "second is indexed `·2`), because one meter window per ride cannot "
        "show two. The green line "
        "is each day's own average watts for this class — the number to follow "
        "over time, with its exact value printed in the table below. The dotted "
        "line is the average of the interval watts across the charted bars, so "
        "each day can be compared to the average of intervals themselves. One "
        "training type and one length class at a time, so two different "
        "intervals never share a bar. Sustained efforts only (ten minutes "
        "and up): a meter window under ten minutes over a session of short "
        "reps is work blended with recoveries, not an interval, so it is not "
        "drawn here — those sessions are reviewed rep by rep in the "
        "Intervals detail."
    )

    opts = iw.day_options(df, iv=iv)
    if opts is None or not len(opts):
        callout("No interval records",
                "This file carries no sustained-effort reading, so there is no "
                "interval to chart by day.", C["red"], "⚠️")
        return

    tsum = (opts.groupby("tt", as_index=False)[["days", "bars", "sessions"]]
            .sum().sort_values("bars", ascending=False))
    t_opts = tsum["tt"].tolist()
    t_lab = {r.tt: f"{r.tt} — {int(r.days):,} day(s), "
                  f"{int(r.bars):,} bar(s), "
                  f"{int(r.sessions):,} session(s)"
           for r in tsum.itertuples()}

    cls_order = [c for c in iw.REP_ORDER]

    def _cls_list(tt: str):
        sub = opts[opts["tt"] == tt]
        have = set(sub["cls"].astype(str))
        return [c for c in cls_order if c in have], sub

    c1, c2 = st.columns([2, 3])
    with c1:
        tt = st.selectbox("Training type", t_opts, index=0,
                          format_func=lambda t: t_lab[t], key="evo_day_type",
                          help="One type at a time. Days are the calendar days "
                               "the chart will draw, bars are the bars it draws "
                               "(two where one day rode two efforts of a class), "
                               "and sessions counts the rides behind them, which "
                               "is higher where one day held more than one.")
    c_opts, csub = _cls_list(tt)
    with c2:
        c_lab = {r.cls: f"{iw.series_name(tt, r.cls)} — {int(r.days):,} day(s), "
                        f"{int(r.bars):,} bar(s), "
                        f"median {iw.fmt_watts(r.med_w)} W over "
                        f"{iw.fmt_rep(r.med_secs)}"
               for r in csub.itertuples()}
        cls = st.selectbox("Interval length", c_opts or ["—"], index=0,
                           format_func=lambda c: c_lab.get(c, c),
                           key="evo_day_cls",
                           help="Intervals of different lengths are never mixed. "
                                "Anything under 22:00 sits in '10-20 min'; every bar and "
                                "row below also shows its exact length.")
        if not c_opts:
            callout("Nothing to chart", f"No {tt} interval length is recorded.",
                    C["orange"], "⚠️")
            return

    S_all = iw.day_series(df, tt, cls, iv=iv)
    if S_all is None or not len(S_all):
        callout("Nothing to chart", f"No {tt} day carries a {cls} interval.",
                C["orange"], "⚠️")
        return

    # Nominal-minute selector — the same rounding the Intervals detail
    # filters on, so a 20:00 never shares a chart with a 28:00 here either.
    # Options and counts come from iw.minute_options (pure function of the
    # frame); everything below reads the filtered frame, so the picker
    # cannot promise bars the chart does not draw. One minute only: no
    # choice, no widget.
    _min_opts, _noms = iw.minute_options(S_all)
    S_all = S_all.assign(_nom=_noms)
    S = S_all
    if len(_min_opts) > 1:
        _m_vals = [v for v, _ in _min_opts]
        _m_lab = dict(_min_opts)
        _m_choice = st.selectbox(
            "Nominal minutes", _m_vals, index=0,
            format_func=lambda m: _m_lab[m], key="evo_day_min",
            help="Same minute rounding as the Intervals detail. A 20:00 and "
                 "a 28:00 are different efforts and are never averaged "
                 "together; narrow here to follow one exact length.")
        if _m_choice != "all":
            S = S_all[S_all["_nom"] == float(_m_choice)].copy()
    if S is None or not len(S):
        callout("Nothing to chart",
                f"No {tt} day carries a {cls} interval at that length.",
                C["orange"], "⚠️")
        return

    has_avg = bool(S["avg_w"].notna().any())
    n_days = int(S["day"].nunique())
    n_rides = int(S.drop_duplicates("day")["n_sessions"].sum())
    mc = st.columns(4)
    with mc[0]:
        metric_card("Efforts charted", f"{len(S):,}",
                    f"{n_days:,} day(s) · "
                    f"{S['day'].min().date()} → {S['day'].max().date()}", "muted")
    with mc[1]:
        metric_card("Median interval", f"{iw.fmt_watts(S['w'].median())} W",
                    f"{iw.fmt_rep(S['secs'].median())} efforts", "accent")
    with mc[2]:
        metric_card("Best effort", f"{iw.fmt_watts(S['w'].max())} W",
                    str(S.loc[S['w'].idxmax(), "day"].date()), "green")
    with mc[3]:
        metric_card("Avg interval watts",
                    f"{iw.fmt_watts(S['w'].mean())} W",
                    "mean of the bars charted", "muted")

    show(_day_figure(S, tt, cls))

    n_reb = int((S["source"] == iw.REBUILD_SRC).sum()) if "source" in S else 0
    st.caption(
        f"{len(S):,} bar(s) across {n_days:,} day(s) of "
        f"**{n_rides:,}** session(s). "
        f"Each bar is one sustained interval of the {cls} class — its watts "
        "and nominal length printed over the bar (exact length in the hover "
        "and the table below). "
        + (f"{n_reb} of them are efforts rebuilt from the detector's "
           f"fragments — the pieces the segmenter cut, joined across breaks "
           f"under 1:30, which is how the second interval of a two-interval "
           f"day reaches this chart at all. "
           if n_reb else "")
        + "**Day avg** is that day's own average across its intervals of this "
        "class, which is what the green line plots. Exact lengths and the "
        "source of every bar are listed below."
    )

    rows = []
    for r in S.itertuples():
        rows.append({
            "Date": str(pd.Timestamp(r.day).date()),
            "Interval (W)": iw.fmt_watts(r.w),
            "Day avg (W)": iw.fmt_watts(getattr(r, "day_avg", float("nan"))),
            "Length": iw.fmt_rep(r.secs),
            "Session length": iw.fmt_rep(r.dur_s),
            "Sessions that day": int(r.n_sessions),
            "Source": str(getattr(r, "source", "") or ""),
        })
    dataframe(pd.DataFrame(rows), height=300)

    with st.expander("What these watts are, and are not"):
        st.markdown(
            f"- **Source.** Every bar names its instrument in the table above "
            f"and on hover. Either the peak-meter reading recorded per session "
            f"— the head unit's best sustained average over the window it "
            f"reports, a real measurement of something real — or an effort "
            f"**rebuilt from the detector's own fragments**: the pieces the "
            f"segmenter cut one long block into, rejoined across breaks under "
            f"1:30, and only where that meter window vouches for the effort "
            f"(its length and watts within tolerance) with no detected effort "
            f"within two minutes of the result. One instrument per bar, never "
            f"two counting the same effort.\n"
            f"- **Not a prescription.** The coach's written target watts come "
            f"from the session comments and stop at 2025 — there are none in "
            f"2026, so nothing here is matched against an intended wattage.\n"
            f"- **Not a threshold test.** Nothing on this page is a validated "
            f"measurement of FTP. A 20-minute effort is a real 20-minute effort "
            f"and nothing more.\n"
            f"- **Never mixed.** One training type and one length class at a "
            f"time. A {cls} interval is never averaged with any other length.\n"
            f"- **n is always visible** — in the picker, in the caption, and in "
            f"the table."
        )


def render(head, ctx):
    page_header(
        "\U0001F4C8",
        "Evolution — the intervals, then the years",
        "The first tab is the interval itself: watts of one rep, one length "
        "class at a time, plotted by day. The line shows the average interval "
        "watts across those days. The second tab compares whole training types "
        "across years. The third is the coach's own prescribed target watts — "
        "a target that evolved over the years, kept apart from the measured "
        "line and never joined to it. Same type, same length class, never "
        "mixed anywhere.",
    )

    # The sidebar range is NOT applied here, on purpose — see the module note.
    st.caption(
        f"Full history, {ctx.df_all['date'].min().date()} → "
        f"{ctx.df_all['date'].max().date()} · **{len(ctx.df_all):,} sessions**. "
        f"The sidebar range filter does not apply to this page: it defaults to "
        f"6 months, which would remove every year being compared."
    )

    t_days, t_years, t_pres = st.tabs([
        "Intervals by day",
        "Year over year — every measure",
        "Prescribed — the coach's target",
    ])

    # Written out of screen order, on purpose. The year-over-year tab below
    # `return`s out of render() whenever a type has no labelled sessions or
    # fewer than two comparable years — which happens on most choices — and a
    # return reached BEFORE this block would leave the third tab permanently
    # empty with no error anywhere. Streamlit tab containers take content in
    # any order: the label order above decides what the reader sees, not the
    # order of these `with` blocks.
    with t_pres:
        prescribed_tab(iw.prescribed(ctx.df_all))

    with t_days:
        _interval_by_day(ctx)

    with t_years:
        s = yoy.prep(ctx.df_all)
        if not len(s):
            callout("No labelled sessions", "No session carries a training type yet.",
                    C["red"], "⚠️")
            return

        scope = yoy.types_in_scope(s, MAIN_TYPES)
        if not len(scope):
            callout("No training types", "None of the 11 training types has sessions.",
                    C["red"], "⚠️")
            return

        # ── Type + metric pickers ───────────────────────────────────────────────
        section("\U0001F5BA\uFE0F What can be compared")

        labels = {r.training_type: f"{r.training_type} — {r.n_sessions:,} sessions, "
                                   f"{r.years} comparable year(s)"
                   for r in scope.itertuples()}
        order = scope["training_type"].tolist()
        default_idx = 0
        c1, c2 = st.columns([2, 2])
        with c1:
            tt = st.selectbox("Training type", order, index=default_idx,
                              format_func=lambda t: labels[t],
                              key="evo_type",
                              help="One type at a time. Types are listed with the most "
                                   "comparable years first; a type with too few cells is "
                                   "still selectable so the gap can be seen.")
        sm = yoy.summary(s, tt)
        with c2:
            cov = yoy.coverage(s, tt)
            # Only offer metrics that have at least one drawable cell for THIS type,
            # so the picker cannot offer a chart that will render nothing.
            usable = [k for k in yoy.METRIC_KEYS if len(yoy.evolution(s, tt, k))]
            metric = st.selectbox(
                "Measure", usable or ["power_avg"],
                index=0,
                format_func=lambda k: yoy.METRIC_BY_KEY[k][1],
                key="evo_metric",
                disabled=not usable,
                help="Median across the sessions in each cell. A cell needs at least "
                     f"{yoy.MIN_CELL_N} sessions carrying the measure to be drawn.",
            ) if usable else "power_avg"

        _, mlabel, munit, mdec, _ = yoy.METRIC_BY_KEY[metric]
        unit_txt = f" {munit}" if munit else ""

        mc = st.columns(4)
        with mc[0]:
            metric_card("Sessions of this type", f"{sm['n_sessions']:,}")
        with mc[1]:
            metric_card("Comparable cells", f"{sm['n_drawable']:,}",
                        f"of {sm['n_cells']:,} cells", "muted")
        with mc[2]:
            yrs = sm["years_drawable"]
            metric_card("Years with data", f"{len(yrs)}" if yrs else "0",
                        f"{yrs[0]}–{yrs[-1]}" if len(yrs) > 1 else
                        (f"{yrs[0]}" if yrs else "none"), "muted")
        with mc[3]:
            metric_card("Threshold watts", "Not comparable",
                        f"measured from {yoy.watts_gate(s).get('first_month') or '—'}",
                        "red")

        if not sm["comparable"]:
            callout(
                "Not enough to compare years",
                f"**{tt}** has sessions in {len(sm['years_drawable'])} year(s) that clear "
                f"the {sm['min_n']}-session floor per duration class. A year-over-year "
                "line needs at least two. Nothing is drawn, because a line through "
                "one point is not a trend.",
                C["orange"], "⚠️")
            return

        # ── Coverage grid ───────────────────────────────────────────────────────
        years = sorted(cov["year"].unique().tolist())
        grid = cov.pivot(index="dur_class", columns="year", values=["n", "drawable"])
        rows = []
        for dcls in yoy.DUR_ORDER:
            sub = cov[cov["dur_class"] == dcls]
            if not len(sub):
                continue
            by_year = sub.set_index("year")
            rec = {"Duration class": dcls}
            for y in years:
                rec[str(y)] = _present(by_year.loc[y]) if y in by_year.index else "—"
            tot = int(sub["n"].sum())
            rec["Total"] = f"{tot:,}"
            rows.append(rec)
        if rows:
            st.markdown("**Sessions per duration class and year** — bold clears the "
                        f"{yoy.MIN_CELL_N}-session floor, `·n` is present but too thin "
                        "to draw, `—` is an empty cell.")
            dataframe(pd.DataFrame(rows), height=200)

        thin = cov[(~cov["drawable"]) & (cov["n"] > 0)]
        if len(thin):
            st.caption(
                f"{len(thin)} cell(s) hold sessions but fall below the floor and are "
                f"left blank: "
                + ", ".join(f"{r.dur_class} {int(r.year)} (n={int(r.n)})"
                            for r in thin.itertuples())
            )

        # ── The evolution chart ─────────────────────────────────────────────────
        section("\U0001F4CA Evolution")

        ev = yoy.evolution(s, tt, metric)
        if not len(ev):
            callout("Nothing to draw", f"No {tt} cell clears the floor for "
                                      f"{mlabel.lower()}.", C["orange"], "⚠️")
            return

        fig = go.Figure()
        classes = [d for d in yoy.DUR_ORDER if d in set(ev["dur_class"].astype(str))]
        for dcls in classes:
            g = ev[ev["dur_class"].astype(str) == dcls].sort_values("year")
            custom = [
                [int(r.year),
                 f"{yoy.fmt_value(metric, r.value)}{unit_txt}",
                 f"n = {int(r.n):,} sessions",
                 f"middle half: {yoy.fmt_value(metric, r.q1)}–{yoy.fmt_value(metric, r.q3)}{unit_txt}"]
                for r in g.itertuples()
            ]
            fig.add_trace(go.Scatter(
                x=g["year"], y=g["value"], mode="lines+markers", name=dcls,
                line=dict(color=_dur_color(dcls), width=2),
                marker=dict(color=_dur_color(dcls), size=8,
                            line=dict(color=C["panel"], width=1)),
                customdata=custom, connectgaps=False,
                hovertemplate="<b>%{fullData.name}</b> · %{x}<br>"
                              "median %{customdata[1]}<br>%{customdata[2]}<br>"
                              "%{customdata[3]}<extra></extra>",
            ))

        # Gaps are already handled by connectgaps=False: a thin year has no point,
        # so the line breaks there instead of being interpolated across it.
        style_figure(
            fig,
            f"{tt} — {mlabel.lower()} by year, one line per duration class"
            f"<br><sup>each point is the median of that cell; the line breaks wherever "
            f"a year has fewer than {yoy.MIN_CELL_N} sessions. Descriptive only — "
            f"observed history, not a cause.</sup>",
            H_STD,
        )
        _lane_legend(fig, classes, min_w=430)
        fig.update_xaxes(dtick=1, tickformat="d")
        fig.update_yaxes(tickformat=",.0f" if mdec == 0 else None)
        show(fig)

        st.caption(
            f"Median {mlabel.lower()} per cell, n on every point. A duration class is "
            "never averaged with another, and no line is drawn through a year that "
            "does not have the sessions to support it."
        )

        # ── Volume by year ──────────────────────────────────────────────────────
        section("\U0001F9EE How much of it was done")
        st.caption("Sessions per year by duration class — how the type was actually "
                   "used, including the years too thin to plot a median.")
        vols = (s[s["tt"] == tt].groupby(["year", "dur_class"]).size()
                .rename("n").reset_index())
        fig_v = go.Figure()
        for dcls in [d for d in yoy.DUR_ORDER if d in set(vols["dur_class"].astype(str))]:
            g = vols[vols["dur_class"].astype(str) == dcls].sort_values("year")
            fig_v.add_trace(go.Bar(
                x=g["year"], y=g["n"], name=dcls,
                marker_color=_dur_color(dcls), opacity=0.85,
                text=[f"{int(v):,}" if v >= 1 else "" for v in g["n"]],
                textposition="outside", textfont=dict(color=C["muted"], size=10),
                hovertemplate="<b>%{fullData.name}</b> · %{x}<br>%{y:,} sessions<extra></extra>",
            ))
        fig_v.update_layout(barmode="stack")
        style_figure(fig_v, f"{tt} — sessions per year by duration class"
                     "<br><sup>counts every session, however few; a bar of 1 is still "
                     "a ride that happened</sup>", H_STD)
        _lane_legend(fig_v, [t.name for t in fig_v.data], min_w=430)
        fig_v.update_xaxes(dtick=1, tickformat="d")
        fig_v.update_yaxes(tickformat=",.0f")
        show(fig_v)

        # ── Compared with the previous comparable year ──────────────────────────
        section("↔️ Compared with the previous comparable year")
        st.caption(
            "The previous year is the last one in the SAME duration class that cleared "
            "the floor — not simply the year before. Where the gap is more than one "
            "year it is stated, so a two-year change is never printed as a one-year "
            "change. A delta is left blank unless both years have the sessions to "
            "support it."
        )

        tbl = yoy.yoy_table(s, tt, metric)
        shown = tbl[tbl["year"].isin(years)].copy()
        out = []
        for r in shown.itertuples():
            if not r.drawable:
                continue
            prev_yr = "—" if pd.isna(r.prev_year) else f"{int(r.prev_year)}"
            prev_n = "—" if pd.isna(r.prev_n) else f"{int(r.prev_n):,}"
            prev_v = "—" if pd.isna(r.prev_value) else f"{yoy.fmt_value(metric, r.prev_value)}"
            gap = "—" if pd.isna(r.gap_years) else f"{int(r.gap_years)}y"
            delta = yoy.fmt_delta(metric, r.delta)
            out.append({
                "Duration class": r.dur_class,
                "Year": int(r.year),
                "Sessions": f"{int(r.n):,}",
                f"Median{' (' + munit + ')' if munit else ''}": yoy.fmt_value(metric, r.value),
                "Compared with": prev_yr,
                "Sessions then": prev_n,
                "Median then": prev_v,
                "Change": delta,
                "Gap": gap,
            })
        if out:
            dataframe(pd.DataFrame(out), height=320)
        else:
            st.info("No cell for this type cleared the floor in any year.")

        med_exact = tbl[tbl["drawable"]].copy()
        if len(med_exact):
            st.caption("Exact session length behind each cell's median — minutes shown "
                       "whole, seconds always visible. Only cells that cleared the "
                       "floor are listed, so no row here rests on a single ride.")
            # Restrict to the (duration class, year) pairs that were actually drawn.
            # Listing every year would put a 1-session median length next to a
            # 37-session one and let the reader assume they were comparable.
            keys = set(zip(med_exact["dur_class"].astype(str),
                           med_exact["year"].astype(int)))
            base = s[s["tt"] == tt]
            ex = (base.groupby(["dur_class", "year"])
                  .agg(dur_s=("dur_s", "median"), n=("dur_s", "size"))
                  .reset_index())
            ex = ex[[(str(r.dur_class), int(r.year)) in keys for r in ex.itertuples()]]
            if len(ex):
                ex["Median length"] = ex["dur_s"].apply(yoy.fmt_dur)
                ex = ex.rename(columns={"dur_class": "Duration class", "year": "Year",
                                        "n": "Sessions"})
                ex = ex[["Duration class", "Year", "Sessions", "Median length"]]
                dataframe(ex.sort_values(["Duration class", "Year"]), height=280)

        # ── The outcome wall ────────────────────────────────────────────────────
        section("\U0001F6A7 Effect on watts — what the data can and cannot answer")
        g = yoy.watts_gate(s)
        if g.get("n_measured"):
            by_year = g["by_year"]
            yr_txt = ", ".join(f"**{y}: {n:,}** reading(s)" for y, n in sorted(by_year.items()))
            comp = g["comparable_years"]
            comp_txt = ", ".join(str(y) for y in comp) if comp else "none"
            callout(
                "Year-over-year threshold watts cannot be compared",
                f"Threshold watts are measured, not modelled: **{g['n_measured']:,}** "
                f"readings of {FTP_AUTO_MIN_S // 60}–{FTP_AUTO_MAX_S // 60} min "
                f"peak-meter efforts, from **{g['first_month']}** to "
                f"**{g['last_month']}** — {g['n_months']} months in total. "
                f"By year: {yr_txt}. A year counts as comparable only with ≥ "
                f"{yoy.MIN_WATTS_YEAR_N} readings across ≥ "
                f"{yoy.MIN_WATTS_YEAR_MONTHS} distinct months, and a comparison "
                f"needs two such years — the years that reach it: **{comp_txt}**. "
                f"{', '.join(str(y) for y in g['years_without'])} contribute "
                f"training data but no threshold reading in this window.",
                C["red"], "🚧")
            st.caption(
                "This page therefore compares the TRAINING — how long, how hard, how "
                "often, at what temperature — across the whole history, and refuses to "
                "draw a watts line that the measurements do not support. A modelled "
                "proxy was tried here once and was wrong: normalised power is present "
                "for 139 of 207 sessions in 2020 but only 26 of 188 in 2026, so it "
                "stops mid-series for a data reason, not a physiological one."
            )
        else:
            callout("No threshold measurement", "No session carries a peak-meter "
                    "threshold reading.", C["red"], "🚧")

        # ── Disclosure ──────────────────────────────────────────────────────────
        with st.expander("How these numbers were built"):
            st.markdown(
                f"- **Grain:** one training type at a time, one duration class at a "
                f"time. No cell mixes two types or two lengths.\n"
                f"- **Floor:** a year-point needs ≥ {yoy.MIN_CELL_N} sessions in that "
                f"cell *and* ≥ {yoy.MIN_CELL_N} of them carrying the measure. Below "
                f"that the point is absent and the line breaks — never interpolated.\n"
                f"- **Statistic:** the median, with the middle half of the sessions "
                f"(IQR) in the hover, because a median can hide a bimodal cell.\n"
                f"- **n is always shown**, next to the number it belongs to. "
                f"{len(s):,} of {len(ctx.df_all):,} sessions carry a label; the other "
                f"{len(ctx.df_all) - len(s):,} are excluded here rather than guessed "
                f"at.\n"
                f"- **Labels are the athlete's own.** A session is only counted under a "
                f"type the athlete filed it under; nothing is classified by intensity "
                f"automatically.\n"
                f"- **Descriptive only.** These are observed medians. They describe "
                f"what was ridden, not what caused anything."
            )
