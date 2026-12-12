# ml/coach_watts.py — coach's WorkoutDescription -> intervals.icu paste steps.
#
# The 2021-2022 prescriptions carry the coach's own text (Catalan prose with
# WU:/MS:/CD: sections). This module parses the STRUCTURE it states and
# renders it as intervals.icu plain-text steps ("- 16m 235-245w"), applying
# the two adjustments agreed for this athlete (Claude session 2026-11-24,
# watts scale re-confirmed 2026-12-07):
#   - watts x (224/270): coach wrote for ~270 W FTP, athlete's real rolling
#     eFTP is 224 W (intervals.icu, 2026-12-06), rounded 5 W. Constant for
#     the whole plan — no invented future fitness.
#   - low-cadence blocks (40-60 rpm) become 80-90 rpm
# Output is WATTS ONLY: the plan tab carries `- 16m 235-245w` steps because
# Wahoo does not parse cadence, so cadence phrases are collected as notes
# instead of being written into the description.
#
# Only atoms the parser recognises become steps. Whatever is left over is
# returned as `residue` so the caller can print it for review, and coach
# prose that is not structure (nutrition, purpose, cadence, terrain) is
# returned as `notes` — nothing is invented, nothing is silently dropped.
import re

EFTP_NOW = 224          # rolling eFTP, intervals.icu 2026-12-06
COACH_FTP = 270         # FTP the coach wrote the 2021-2022 texts against
WATTS_SCALE = EFTP_NOW / COACH_FTP   # ≈ 0.83
# Target for reps the coach left without watts (`30"MÀX`, seated stomps).
# The athlete's OWN number, given 2026-12-08: "30 sec could hold 320-330
# [in summer] … now 300w best case scenario". Not scaled — it is already
# his current capacity, not a coach value written against 270 W FTP.
MAX_EFFORT_W = 300
# Seated 10 s stomps: STRENGTH work, not a sprint — the athlete set the range
# himself on 2026-12-13 ("350-375 range"), above the 300 W 30 s max effort.
# His own current number, so it is never passed through the coach-FTP scale.
STOMP_LO, STOMP_HI = 350, 375
LOW_CAD_RE = re.compile(r"(\d+)\s*-\s*(\d+)\s*rpm", re.I)


def scale_w(w) -> int:
    """Coach's watts -> athlete's watts (x224/270, rounded to 5 W)."""
    return int(round(float(w) * WATTS_SCALE / 5.0)) * 5


def watts_range(lo, hi) -> str:
    """(155, 165) -> '140-150w'; equal after scaling -> '145w'."""
    a, b = scale_w(lo), scale_w(hi)
    return f"{a}-{b}w" if a != b else f"{a}w"


def cadence_fix(text: str) -> str:
    """40-60 rpm -> 80-90 rpm (agreed: no low-cadence work)."""
    return LOW_CAD_RE.sub(
        lambda m: ("80-90rpm"
                   if int(m.group(1)) <= 60 else m.group(0)), text)


def fmt_dur(secs: float) -> str:
    """Seconds -> intervals.icu duration: <60 s -> '30s', 270 -> '4m30s'."""
    secs = float(secs)
    if secs < 60:
        return f"{int(secs)}s"
    mins, rem = divmod(secs, 60.0)
    if abs(rem) < 1e-6:
        return f"{int(mins)}m"
    if abs(rem - round(rem)) < 1e-6:
        return f"{int(mins)}m{int(round(rem))}s"
    return f"{mins:.1f}m"


# ── duration tokens the coach writes ────────────────────────────────────
# 10' = 10 min, 30" = 30 s, 2'30H = 2 h 30, 1'30H = 1 h 30, 4h = 4 h,
# 3'30h = 3 h 30, 2'50" = 2 min 50 s.
_D_HMS = re.compile(r"^(\d+)'(\d+)H$", re.I)
_D_HM = re.compile(r"^(\d+)'(\d+)h$", re.I)
_D_H = re.compile(r"^(\d+)[hH]$")
_D_MS = re.compile(r"^(\d+)'(\d+)\"$")
_D_M = re.compile(r"^(\d+)'$")
_D_S = re.compile(r"^(\d+)\"$")

# the same shapes as a group inside a bigger pattern
_DUR = r"\d+'(?:\d+[Hh]|\d+\"|)?|\d+[hH]|\d+\""


def parse_dur(tok: str):
    """Duration token -> seconds, or None when unrecognised."""
    t = tok.strip()
    m = _D_HMS.match(t) or _D_HM.match(t)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60
    m = _D_H.match(t)
    if m:
        return int(m.group(1)) * 3600
    m = _D_MS.match(t)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = _D_M.match(t)
    if m:
        return int(m.group(1)) * 60
    m = _D_S.match(t)
    if m:
        return int(m.group(1))
    return None


# a duration token anywhere in prose
_DUR_TOK = re.compile(
    r"(\d+'(?:\d+[Hh]|\d+\"|)|\d+[hH]|\d+\")(?![\d'])")


def find_dur(text: str, pos: int = 0):
    """First duration token at/after pos -> (seconds, start, end) or None."""
    m = _DUR_TOK.search(text, pos)
    if not m:
        return None
    secs = parse_dur(m.group(1))
    if secs is None:
        return None
    return secs, m.start(1), m.end(1)


# ── coach prose that is NOT structure ───────────────────────────────────
# Each match is lifted out of the body before scanning and returned in
# `notes`. Watts inside a note are scaled too, otherwise a note saying
# "do not exceed 210w" would contradict a workout whose steps were scaled.
_NOTE_RULES = [
    # *RUBEN, INGERIR … / *INGERIR … / *CONSUMIR … / OBJECTIU: …
    re.compile(r"\*(?!\s*\d+\s*-\s*\d+\s*pols)[^\n]*", re.I),
    re.compile(r"OBJECTIU\s*:[^\n]*", re.I),
    re.compile(r"\b(?:INGERIR|CONSUMIR)\s+[^\n.!?]*[.!?]", re.I),
    # "Durant la 2ª hora, m'has d'incloure 3x30" …" — the prose around an
    # embedded block; the block itself stays, the lead-in goes
    re.compile(r"(?:i\s+)?durant la .*?(?:incloure|repetir els)", re.I),
    # "Completar fins 4h per sota 155w." — a session total + a cap
    re.compile(r"completar\s+(?:fins|hasta)\s+\S+\s+per sota\s+\d+\s*w"
               r"[\s.]*", re.I),
    # (15"de peu+15"sentat) — how a 30" rep is split, not a step
    re.compile(r"\(\s*\d+\"\s*de\s+peu\s*\+\s*\d+\"[^)]*\)", re.I),
    # "+10' seguits." in the FONS rides — prose whose meaning is unclear
    # (asked the athlete 2026-12-08, kept visible in notes until answered)
    re.compile(r"\+\d+'\s*seguits\.?", re.I),
    # 115-130 pols (mitja)  — a heart-rate cap, not a step
    re.compile(r"\*?\s*\d+\s*-\s*\d+\s*pols\s*\([^)]*\)", re.I),
    # (començar amb 1500KJ DESPESA ENERGÈTIC)
    re.compile(r"\(\s*comen[çc]ar amb[^)]*\)", re.I),
    # Sortir amb disponibilitat mitjana de hidrats.
    re.compile(r"Sortir amb disponibilitat[^.]*\.", re.I),
    # amb cadència entre 80-85 rpm / cadencia entre 85-90rpm
    re.compile(r"amb\s+cad[èe]ncia\s+entre\s+\d+\s*-\s*\d+\s*rpm", re.I),
    re.compile(r"cad[èe]ncia\s+entre\s+\d+\s*-\s*\d+\s*rpm", re.I),
    # (50-60rpm sentat) / (80-85rpm)
    re.compile(r"\(\s*\d+\s*-\s*\d+\s*rpm[^)]*\)", re.I),
    # sense sobrepassar els 210w — a cap, scaled like every other watt
    re.compile(r"sense\s+sobrepassar\s+els\s+\d+\s*w", re.I),
    # (mitja) / (media) / (pujada)
    re.compile(r"\(\s*(?:media|mitja)\s*\)", re.I),
    re.compile(r"\(\s*pujada\s*\)", re.I),
]

_W_IN_NOTE = re.compile(r"(\d+)\s*w\b", re.I)


def _scale_note(text: str) -> str:
    """Apply the agreed watts scale to watts mentioned inside a note."""
    return _W_IN_NOTE.sub(lambda m: f"{scale_w(m.group(1))}w", text)


def _extract_notes(body: str):
    """Lift coach prose out of `body` -> (clean body, [note, ...])."""
    notes = []
    for rx in _NOTE_RULES:
        def _grab(m):
            s = m.group(0).strip()
            if s:
                notes.append(_scale_note(s))
            return " "
        body = rx.sub(_grab, body)
    body = re.sub(r"\s+", " ", body).strip()
    return body, notes


# ── structural rules ────────────────────────────────────────────────────
_RE_WU = re.compile(r"\bWU\s*:", re.I)
_RE_MS = re.compile(r"\bMS\s*:", re.I)
_RE_CD = re.compile(r"\bCD\s*:", re.I)

# One place for the coach's duration shapes so a fix lands everywhere:
# `10'` `30"` `10'30"` `2'30H` `1'30H` `4h` `3'30h` `2'50"`.
DURG = r"\d+(?:'\d+(?:[Hh]|\"|)?|\d+\"|')|\d+[hH]|\d+\""

# (15'RECUP -155w) / (2'50" recup -170w) / (10'r entre blocs -155w)
_RE_REST = re.compile(
    r"\((" + DURG + r")\s*['\"]?\s*(?:r|recup)"
    r"(?:[^)]*?-\s*(\d+)\s*w)?[^)]*\)", re.I)
# 20' entre blocs / (30' entre blocs) — the recovery BETWEEN blocks
_RE_ENTREBLOCS = re.compile(
    r"\(?\s*(\d+')\s*(?:r|recup)?\s*entre blocs"
    r"(?:[^)]*?-\s*(\d+)\s*w)?[^)]*\)?", re.I)
# 30' entre 155-170w / 4h en terreny variat entre 155-165w /
# 10' pujada 265-280w (the coach drops `entre` on the short form)
_RE_STEADY = re.compile(
    r"(" + DURG + r")\s*(?:[a-zà-ÿ0-9,]+\s+)*?"
    r"(\d+)\s*-\s*(\d+)\s*w", re.I)
# COMPLETAR FINS 2'30H entre 155-170w (CD: duration is the SESSION total)
_RE_TOTAL = re.compile(
    r"completar\s+(?:fins|hasta)\s+(" + DURG + r")", re.I)
# 2x15' pujada entre 245-265w / 3x20' terreno llano entre 195-210w
_RE_REPS = re.compile(
    r"(\d+)\s*x\s*(" + DURG + r")\s*"
    r"(?:[a-zà-ÿ%]*\s+)*?entre\s*(\d+)\s*-\s*(\d+)\s*w", re.I)
# 2x10' pujada 250-265w — the coach drops `entre` on the short form
_RE_REPS_W = re.compile(
    r"(\d+)\s*x\s*(" + DURG + r")\s*"
    r"(?:[a-zà-ÿ%]*\s+)*?(\d+)\s*-\s*(\d+)\s*w", re.I)
# 3x30" MÀX amb 4'30" recup entre intervals / 3x30" (4'30"recup) /
# 10x10" … (2'50" recup -170w) — the work rep AND the recovery after it,
# including the target the coach hung on the recovery and the closing paren
_RE_REPS_RECUP = re.compile(
    r"(\d+)\s*x\s*(\d+\")\s*(?:[-+]?\s*(\d+)\s*w)?\s*"
    r"[^()]{0,120}?\(?\s*(" + DURG + r")\s*['\"]?\s*"
    r"(?:r|recup)[a-zà-ÿ]*(?:\s+entre\s+[a-zà-ÿ]+)?"
    r"(?:\s*-\s*(\d+)\s*w)?\s*\)?", re.I)
# 2X5' pujada entre 300-310w/ 5'recup — slash joins work and its recovery
_RE_REPS_SLASH = re.compile(
    r"(\d+)\s*x\s*(" + DURG + r")\s*"
    r"(?:[a-zà-ÿ%]*\s+)*?entre\s*(\d+)\s*-\s*(\d+)\s*w\s*/\s*"
    r"(" + DURG + r")\s*['\"]?\s*(?:r|recup)[a-z]*", re.I)
# 8x30" entre 350-365w / 30" entre 170-180w  (Billat on/off pairs)
_RE_BILLAT = re.compile(
    r"(\d+)\s*x\s*(\d+)\"\s*(?:entre\s*)?(\d+)\s*-\s*(\d+)\s*w\s*/\s*"
    r"(\d+)\"\s*(?:entre\s*)?(\d+)\s*-\s*(\d+)\s*w", re.I)
# 10x30" 335-350w/60"170-180w and 15x30" pujada +380w/60" 155-165w
_RE_BILLAT2 = re.compile(
    r"(\d+)\s*x\s*(\d+)\"\s*(?:pujada\s+)?[-+]?\s*"
    r"(\d+)(?:\s*-\s*(\d+))?\s*w\s*/\s*(\d+)\"\s*[-+]?\s*"
    r"(\d+)(?:\s*-\s*(\d+))?\s*w", re.I)
# 6x10" sprint +700W lleugera pujada
_RE_SPRINT = re.compile(
    r"(\d+)\s*x\s*(\d+)\"\s*sprint\s*\+\s*(\d+)\s*w"
    r"(?:\s+(?:en\s+)?(?:lleugera\s+)?pujada)?", re.I)
# 4x30" +530W (15"de peu+15"sentat) — no `sprint` word
_RE_SPRINT2 = re.compile(
    r"(\d+)\s*x\s*(\d+)\"\s*\+\s*(\d+)\s*w", re.I)
# 4x30" pujada sentat entre 95-105rpm (+310W)
_RE_REPRANGE = re.compile(
    r"(\d+)\s*x\s*(\d+)\"\s*[^()]*\(\s*\+\s*(\d+)\s*w\s*\)", re.I)
# 6X4' pujada 10% entre 40-50rpm (sentat, per sota 265w)
# the quote must be INSIDE the group: parse_dur('4') is None, and a None
# would swallow the whole work block without emitting or flagging it
_RE_TORQUE = re.compile(
    r"(\d+)\s*x\s*(\d+')\s*.*?per sota\s*(\d+)\s*w", re.I)
# 10x10" en lleugera pujada arrencant … (no watts on the rep itself);
# the end is found in _emit because the prose itself contains a `/` (10k/h)
_RE_STOMP = re.compile(
    r"(\d+)\s*x\s*(\d+)\"\s*(?:en\s+)?(?:lleugera\s+)?pujada\b", re.I)
# 3X8' pujada (30"+420W +7'30" 252-280W) — a ladder inside every rep
_RE_REPS_LADDER = re.compile(
    r"(\d+)\s*x\s*(\d+)'\s*[^()]*\(", re.I)
# 15' (1'-300w 2' 265w 4' 250w 8' 240w) — one ladder block
_RE_LADDER = re.compile(
    r"(" + DURG + r")\s*\(([^()]*)\)", re.I)
# 2 blocs / 3 BLOCS — the coach wraps a whole pattern in N blocks
_RE_BLOCKHEAD = re.compile(r"(\d+)\s*blocs?\b", re.I)

# ladder item duration: `4'` `30"` `7'30"` `2'30H`. It must NOT swallow the
# watts digits — `3'280w` is 3' + 280w, and the greedy form backtracks to
# `3'28` + `0w`, whose parse fails and would reject the whole ladder.
_LAD_DUR = r"\d+'(?:\d{1,2}[Hh\"])|\d+'|\d+[hH]|\d+\""
# one item of a ladder: `4' 250w`, `2'-295w`, `3'280w`, `30"MÀX`
_LADDER_ITEM = re.compile(
    r"(" + _LAD_DUR + r")\s*[-+]?\s*"
    r"(?:(\d+)(?:\s*-\s*(\d+))?\s*w|(?:M[ÀÁA]X|MAX))", re.I)
_LADDER_GAP = re.compile(r"^[\s+,.]*$")

# a recovery that follows a repeat block and belongs INSIDE it.
# `\)*` first: the previous rule may end right before the closing paren of
# its own group (`… per sota 265w) (4'recup …`), which would block the match.
_RE_ABSORB = re.compile(
    r"^[\s/]*\)*\s*\(?\s*(" + DURG + r")\s*['\"]?\s*"
    r"(?:r|recup)(?:[^)]*?-\s*(\d+)\s*w)?[^)]*\)?", re.I)

# a block region opens with the coach's own filler word
_BLOCK_FILLER = re.compile(r"^\s*(?:de|pujada)\s+", re.I)
# where a stomp's prose ends: before the recovery that follows it
_STOMP_END = re.compile(r"\s*\(\d")
# the athlete's own word for a seated stomp (`SENTAT AMB PINYONS BAIXOS`).
# Needed inside the reps-with-recovery rule, which outranks the stomp rule on
# a tie and would otherwise hand a stomp the 30 s max-effort default.
_SEATED = re.compile(r"sentat|piny[oó]", re.I)

_PUNCT = re.compile(r"^[\s.,;:/()\-+]*$")

# source section label -> intervals.icu section header
_HEADERS = {"WU": "Warmup", "MS": "Main Set", "CD": "Cooldown",
            "Main": "Main Set"}


def _step(dur_secs, wtxt, cue=""):
    d = fmt_dur(dur_secs)
    return f"- {cue}{d} {wtxt}".rstrip()


def _split_sections(text: str) -> list:
    """WU:/MS:/CD: markers -> [(label, body)]; no markers -> [('Main', t)]."""
    marks = [(m.start(), m.group(0).upper().rstrip(" :"))
             for m in (_RE_WU.search(text), _RE_MS.search(text),
                       _RE_CD.search(text)) if m]
    if not marks:
        return [("Main", text)]
    marks.sort()
    out = []
    if marks[0][0] > 0:
        out.append(("Main", text[:marks[0][0]]))
    for i, (pos, label) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[pos:end]
        body = re.sub(r"^[A-Za-z]{2,3}\s*:", "", body).strip()
        out.append((label, body))
    return out


def _parse_ladder(content: str):
    """`4' 250w+3'280w+30"MÀX` -> [(secs, lo|None, hi|None), ...] or None.

    None means the content is not a ladder (so the caller can fall back to
    another rule instead of emitting something wrong).
    """
    items, pos = [], 0
    for m in _LADDER_ITEM.finditer(content):
        gap = content[pos:m.start()]
        if not _LADDER_GAP.match(gap):
            return None
        secs = parse_dur(m.group(1))
        if secs is None:
            return None
        if m.group(2):
            lo, hi = m.group(2), m.group(3) or m.group(2)
            items.append((secs, lo, hi))
        else:
            items.append((secs, None, None))
        pos = m.end()
    if not items or not _LADDER_GAP.match(content[pos:]):
        return None
    return items


def _ladder_steps(content: str):
    """Ladder content -> item list, or None when it does not parse."""
    parsed = _parse_ladder(content)
    if parsed is None:
        return None
    out = []
    for secs, lo, hi in parsed:
        # no watts on the item (`30"MÀX`) -> the athlete's stated max-effort
        # target rather than an empty step
        wtxt = f"{MAX_EFFORT_W}w" if lo is None else watts_range(lo, hi)
        out.append(("step", secs, wtxt))
    return out


# ── the scanner ─────────────────────────────────────────────────────────
# Order matters only for exact ties: the earliest match wins, and the first
# rule listed takes a tie. Specific rules therefore come first.
_RULES = [
    ("rest", _RE_REST),
    ("entreblocs", _RE_ENTREBLOCS),
    ("block", _RE_BLOCKHEAD),
    ("reps_slash", _RE_REPS_SLASH),
    ("billat", _RE_BILLAT),
    ("billat2", _RE_BILLAT2),
    ("torque", _RE_TORQUE),
    ("sprint", _RE_SPRINT),
    ("sprint2", _RE_SPRINT2),
    ("reprange", _RE_REPRANGE),
    ("reps_ladder", _RE_REPS_LADDER),
    ("reps", _RE_REPS),
    ("reps_w", _RE_REPS_W),
    ("reps_recup", _RE_REPS_RECUP),
    ("stomp", _RE_STOMP),
    ("ladder", _RE_LADDER),
    ("steady", _RE_STEADY),
]

_REPEAT_RULES = {"reps_slash", "billat", "billat2", "torque", "sprint",
                 "sprint2", "reprange", "reps_ladder", "reps", "reps_w",
                 "reps_recup", "stomp"}


def _valid(name, m, body):
    """Rules that need the matched text to actually parse."""
    if name in ("reps_ladder", "ladder"):
        g = m.group(2) if name == "ladder" else None
        if name == "reps_ladder":
            inner = body[m.end() - 1:]
            close = inner.find(")")
            if close < 0:
                return False
            g = inner[1:close]
        return _parse_ladder(g) is not None
    return True


def _scan(body: str, label: str):
    """Body (notes already lifted) -> (items, residue)."""
    items, residue = [], []
    pos, guard = 0, 0
    while pos < len(body) and guard < 300:
        guard += 1
        best = None
        for name, rx in _RULES:
            m = rx.search(body, pos)
            if not m or not _valid(name, m, body):
                continue
            if best is None or m.start() < best[1].start():
                best = (name, m)
        if best is None:
            rest = body[pos:].strip()
            if rest and not _PUNCT.match(rest):
                residue.append(rest)
            break
        name, m = best
        gap = body[pos:m.start()].strip()
        if gap and not _PUNCT.match(gap):
            residue.append(gap)
        before = len(items)
        end = _emit(name, m, body, label, items, residue)
        # a rule that eats text but emits nothing would drop the coach's
        # prescription silently — flag it instead of losing it
        if len(items) == before and name != "block":
            frag = body[m.start():max(end, m.end())].strip()
            if frag and not _PUNCT.match(frag):
                residue.append(f"[{name}] {frag}")
        pos = max(end, m.end())
    return items, residue


def _emit(name, m, body, label, items, residue) -> int:
    """Append the items `name` describes; return the consumed end offset."""
    if name == "block":
        return _emit_block(m, body, label, items, residue)

    end = m.end()
    if name == "rest":
        secs = parse_dur(m.group(1))
        if secs:
            items.append(("step", secs,
                          f"{scale_w(m.group(2))}w" if m.group(2) else ""))
    elif name == "entreblocs":
        secs = parse_dur(m.group(1))
        if secs:
            items.append(("step", secs,
                          f"{scale_w(m.group(2))}w" if m.group(2) else ""))
    elif name == "reps_slash":
        n, dur, lo, hi, rdur = m.groups()
        secs, rsecs = parse_dur(dur), parse_dur(rdur)
        if secs:
            items.append(("repeat", int(n),
                          [("step", secs, watts_range(lo, hi)),
                           ("step", rsecs or 0, "")]))
    elif name in ("billat", "billat2"):
        n, on_s, lo, hi, off_s, olo, ohi = m.groups()
        if name == "billat2":          # single-value halves are legal
            hi, ohi = hi or lo, ohi or olo
        items.append(("repeat", int(n),
                      [("step", int(on_s), watts_range(lo, hi)),
                       ("step", int(off_s), watts_range(olo, ohi))]))
    elif name == "torque":
        n, dur, w = m.groups()
        if parse_dur(dur):
            items.append(("repeat", int(n),
                          [("step", parse_dur(dur), f"{scale_w(w)}w")]))
    elif name in ("sprint", "sprint2", "reprange"):
        n, dur, w = m.groups()
        items.append(("repeat", int(n),
                      [("step", int(dur), f"{scale_w(w)}w")]))
    elif name == "reps_ladder":
        inner = body[m.end() - 1:]
        close = inner.find(")")
        steps = _ladder_steps(inner[1:close])
        if steps:
            items.append(("repeat", int(m.group(1)), steps))
            end = m.end() - 1 + close + 1
    elif name in ("reps", "reps_w"):
        n, dur, lo, hi = m.groups()
        secs = parse_dur(dur)
        if secs:
            items.append(("repeat", int(n),
                          [("step", secs, watts_range(lo, hi))]))
    elif name == "reps_recup":
        n, dur, workw, rdur, rw = m.groups()
        secs, rsecs = parse_dur(dur), parse_dur(rdur)
        if secs:
            # no watts on the rep -> the athlete's own number, never scaled:
            # a seated stomp is STRENGTH work (350-375 W), anything else the
            # coach left bare (`30"MÀX`) is the 300 W max-effort target.
            if workw:
                wtxt = f"{scale_w(workw)}w"
            elif _SEATED.search(m.group(0)):
                wtxt = f"{STOMP_LO}-{STOMP_HI}w"
            else:
                wtxt = f"{MAX_EFFORT_W}w"
            items.append(("repeat", int(n),
                          [("step", secs, wtxt),
                           ("step", rsecs or 0,
                            f"{scale_w(rw)}w" if rw else "")]))
    elif name == "stomp":
        # no watts on the rep itself: the athlete's stated max-effort target,
        # and the coach's prose runs until the recovery that follows it
        # (the prose itself contains `/`, e.g. `10k/h`)
        sm = _STOMP_END.search(body, m.end())
        end = sm.start() if sm else len(body)
        items.append(("repeat", int(m.group(1)),
                      [("step", int(m.group(2)),
                        f"{STOMP_LO}-{STOMP_HI}w")]))
    elif name == "ladder":
        steps = _ladder_steps(m.group(2))
        if steps:
            items.extend(steps)
            end = m.end()
    elif name == "steady":
        secs = parse_dur(m.group(1))
        if secs:
            items.append(("step", secs, watts_range(m.group(2), m.group(3))))

    # a recovery written straight after a repeat belongs inside it
    if name in _REPEAT_RULES and items and items[-1][0] == "repeat":
        am = _RE_ABSORB.search(body[end:])
        if am and "entre blocs" not in am.group(0).lower():
            rsecs = parse_dur(am.group(1))
            if rsecs:
                rw = am.group(2)
                items[-1] = ("repeat", items[-1][1],
                             items[-1][2] + [
                                 ("step", rsecs,
                                  f"{scale_w(rw)}w" if rw else "")])
                end += am.end()
    return end


def _emit_block(m, body, label, items, residue) -> int:
    """`N blocs BODY (recovery) TRAILING` -> N copies with the recovery
    between them. Nested repeats are not supported by intervals.icu, so the
    copies are emitted as sequential same-level blocks."""
    n = int(m.group(1))
    start = m.end()
    nxt = _RE_BLOCKHEAD.search(body, start)
    region_end = nxt.start() if nxt else len(body)
    region = body[start:region_end]
    region = _BLOCK_FILLER.sub("", region, count=1)
    trailing = ""

    eb = _RE_ENTREBLOCS.search(region)
    rest_w = None
    if eb:
        inner, block_rest, trailing = region[:eb.start()], eb.group(0), \
            region[eb.end():]
        rest_w = eb.group(2)
    else:
        # no `entre blocs` marker: a recovery closing the region is the
        # block recovery (the coach writes both forms)
        hm = None
        for hm_c in re.finditer(
                r"\s*\((" + DURG + r")\s*['\"]?\s*"
                r"(?:r|recup)(?:[^)]*?-\s*(\d+)\s*w)?[^)]*\)\s*$",
                region, re.I):
            hm = hm_c
        if hm:
            inner, block_rest, rest_w = region[:hm.start()], hm.group(0), \
                hm.group(2)
        else:
            inner, block_rest = region, None

    inner_items, res = _scan(inner, label)
    residue.extend(res)
    rest_items = []
    if block_rest:
        rm = re.match(
            r"\s*\(?(" + DURG + r")", block_rest, re.I)
        rsecs = parse_dur(rm.group(1)) if rm else None
        if rsecs:
            rest_items = [("step", rsecs,
                           f"{scale_w(rest_w)}w" if rest_w else "")]

    for i in range(max(n, 1)):
        items.extend(inner_items)
        if rest_items and (i < n - 1 or n == 1):
            items.extend(rest_items)
    if trailing.strip():
        t_items, res = _scan(trailing, label)
        residue.extend(res)
        items.extend(t_items)
    return region_end


def _render(items) -> list:
    """Item tree -> flat intervals.icu lines.

    Every repeat is expanded into n copies of its inner steps. No 'Nx'
    header is ever written: the athlete confirmed (2026-12-12) that on
    his setup intervals.icu/Wahoo collapse an 'Nx' block into a single
    stuck-at-first-rep interval instead of n separate reps, so the only
    unambiguous form is one step per line.
    """
    out = []
    for it in items:
        if it[0] == "step":
            out.append(_step(it[1], it[2]))
        else:
            _, n, inner = it
            for _ in range(max(int(n), 1)):
                out.extend(_render(inner))
            out.append("")
    while out and out[-1] == "":
        out.pop()
    return out


def _render_section(label, items) -> list:
    """One source section -> header + flat steps (repeats expanded)."""
    hdr = _HEADERS.get(label, "Main Set")
    return [hdr] + _render(items)


def total_secs(items) -> float:
    """Planned seconds, repeat blocks multiplied (as the device will run)."""
    tot = 0.0
    for it in items:
        if it[0] == "step":
            tot += it[1]
        else:
            tot += it[1] * total_secs(it[2])
    return tot


# ── sets that belong INSIDE the long ride ──────────────────────────────
# `Durant la 2ª+3ª+4ª hora, m'has d'incloure 3x30" MÀX …` — the coach
# names the hours a set belongs to. Two things follow from that wording,
# both agreed with the athlete (2026-12-08):
#   - one set per hour he names. He compresses `2ª+3ª+4ª` into a single
#     clause, so the scan finds the pattern once and would render 1 of 3;
#   - the sets sit INSIDE the length he states. `4h … Completar fins 4h`
#     is 4h in total (his plan: 4.0h; the athlete rode 3.95h in 2022),
#     not 4h of steady riding plus the sets on top.
_HOUR_CLAUSE = re.compile(
    r"durant\s+la\s+((?:\d\s*[ªº]\s*(?:\+\s*)?)+)\s*hora", re.I)
_HOUR_NUM = re.compile(r"(\d)")
_HOUR_SECS = 3600


def _hours_named(text: str) -> list:
    """Hours the coach names in `durant la Nª hora` clauses, sorted."""
    hours = []
    for m in _HOUR_CLAUSE.finditer(text):
        hours.extend(int(n) for n in _HOUR_NUM.findall(m.group(1)))
    return sorted(set(hours))


def _place_by_hour(items, hours):
    """Opening steady step + repeat blocks -> sets inside their hours.

    The section must be exactly [long steady, repeats…] and the steady a
    whole number of hours long; otherwise nothing is touched, so a workout
    this rule does not describe keeps the shape the scan gave it. Every
    hour still totals its own length, so the session keeps its planned
    duration — only where the sets sit changes.
    """
    if not hours or not items or items[0][0] != "step":
        return items
    steady = items[0]
    reps = [it for it in items[1:] if it[0] == "repeat"]
    if len(reps) != len(items) - 1 or steady[1] < 2 * _HOUR_SECS:
        return items
    if steady[1] % _HOUR_SECS or max(hours) * _HOUR_SECS > steady[1]:
        return items
    if any(total_secs([r]) >= _HOUR_SECS for r in reps):
        return items
    if len(reps) != len(hours):
        if len(reps) != 1:
            return items              # more than one block: do not guess
        reps = reps * len(hours)      # one clause covers every hour named
    out, used = [], 0
    for h in range(1, int(steady[1] // _HOUR_SECS) + 1):
        if h in hours:
            out.append(reps[used])
            used += 1
            rest = _HOUR_SECS - total_secs([reps[used - 1]])
            if rest > 0:
                out.append(("step", rest, steady[2]))
        else:
            out.append(("step", _HOUR_SECS, steady[2]))
    return out


def parse(text: str) -> dict:
    """Coach's prose -> {'steps': [...], 'residue': [...], 'notes': [...]}.

    Steps are intervals.icu plain-text lines (section headers and repeat
    blocks included); residue holds every fragment no rule recognised, and
    notes holds the coach prose that is not structure — both for review.
    """
    text = cadence_fix(re.sub(r"\s+", " ", str(text))).strip()
    sections = _split_sections(text)
    notes, residue = [], []
    parsed = []          # (label, items)
    cd_total = None
    cd_wtxt = ""
    for label, body in sections:
        if label == "CD":
            mt = _RE_TOTAL.search(body)
            if mt:
                cd_total = parse_dur(mt.group(1))
                body = body[:mt.start()] + body[mt.end():]
            # with a session total stated, `entre X-Yw` is the cooldown
            # target, not a step of its own: keep it for the CD step and
            # take it out of the body so it cannot be scanned twice
            if cd_total is not None:
                cm = re.search(r"entre\s*(\d+)\s*-\s*(\d+)\s*w", body, re.I)
                if cm:
                    cd_wtxt = watts_range(cm.group(1), cm.group(2))
                    body = body[:cm.start()] + body[cm.end():]
        body, nts = _extract_notes(body)
        notes.extend(nts)
        items, res = _scan(body, label)
        residue.extend(f"[{label}] {r}" for r in res)
        parsed.append((label, items))

    # sets the coach placed inside a stated session length -> inside it
    hours = _hours_named(text)
    if hours:
        for i, (label, items) in enumerate(parsed):
            placed = _place_by_hour(items, hours)
            if placed is not items:
                parsed[i] = (label, placed)

    # CD with a stated session total -> cooldown = total - ridden so far
    if cd_total is not None:
        ridden = sum(total_secs(it) for l, it in parsed if l != "CD")
        left = cd_total - ridden
        if 0 < left <= 6 * 3600:
            for i, (label, items) in enumerate(parsed):
                if label == "CD":
                    parsed[i] = (label, items + [("step", left, cd_wtxt)])

    steps = []
    for label, items in parsed:
        if steps:
            steps.append("")
        steps.extend(_render_section(label, items))
    return {"steps": steps, "residue": residue, "notes": notes}
