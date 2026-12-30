"""Static, non-executing SPICE deck scanner / sanitiser.

Nothing here runs a deck, a .control block or any command.  It only reads text,
classifies it, and (for a strict whitelist of plain analysis commands) rewrites a
`.control` block into the equivalent dot-cards so that no script is ever executed.
"""
import re
from collections import Counter

ANALYSES = ("op", "dc", "ac", "tran", "noise", "tf", "pz", "sens", "disto", "sp", "pss")
OUTPUT_CARDS = ("print", "plot", "probe", "width", "four", "meas", "measure")

# control commands that are pure analysis launchers (-> dot cards)
CTRL_ANALYSIS = set(ANALYSES) - {"sp", "pss"}
# control commands that never change numerical results of the analyses we derive
CTRL_HARMLESS = {"run", "quit", "exit", "echo", "print", "plot", "display", "save", "listing",
                 "settype", "set", "unset", "rusage", "status", "version", "edit"}
CTRL_SET_OK = re.compile(r"^(noaskquit|nobreak|noacct|nomoremode|moremode|nopage|noprintscale|nolinprint|"
                         r"color\d+|nosort|ngdebug|ngbehavior=\w+)$", re.I)
CTRL_OPTION = {"option", "options"}

QUOTED_PATH = re.compile(r"""["'](?:[^"']*[A-Za-z_.~]/[A-Za-z_.][^"']*|[^"']*\\[^"']*|[~/][^"']*|[^"']*[A-Za-z_]\.[A-Za-z]\w{0,5})["']""")
BARE_PATH = re.compile(r"(?:^|[\s=(,])(?:~|\.{0,2})?/?[\w.\-]*[/\\][\w./\\\-]*\.[A-Za-z]\w*(?=$|[\s,)])")
FILE_ARG = re.compile(r"\b(file|input_file|stimulus|vcd|table|pwl_file|source_file|filename)\s*=\s*[\"']?[\w./\\~-]+\.[A-Za-z]\w*", re.I)
RANDOM_TOK = re.compile(r"\b(trnoise|trrandom|agauss|aunif|gauss|sgauss|unif|rnd|rand|random|seed)\b|\bmonte", re.I)
SHELLISH = re.compile(r"\b(shell|system|exec|python|spiceinit)\b", re.I)
PLUGINISH = re.compile(r"\b(osdi|pre_osdi|codemodel|ngspice\.so)\b", re.I)


def read_text(path, limit=8_000_000):
    with open(path, "rb") as fh:
        raw = fh.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("deck larger than %d bytes" % limit)
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _strip_inline(line):
    # ngspice: ';' and ' $' start an inline comment (outside of quotes; approximate)
    for sep in (";", " $", "\t$"):
        i = line.find(sep)
        if i >= 0:
            line = line[:i]
    return line


def logical_lines(text):
    """Return (title, [(lineno, joined_line)]) with comments removed and '+' continuations joined.
    The first physical line is the title and is never a card (ngspice semantics)."""
    phys = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    title = phys[0] if phys else ""
    out = []
    for n, raw in enumerate(phys[1:], start=2):
        s = raw.strip()
        if not s or s.startswith("*"):
            continue
        s = _strip_inline(s).rstrip()
        if not s:
            continue
        if s.startswith("+") and out:
            out[-1] = (out[-1][0], out[-1][1] + " " + s[1:].strip())
        else:
            out.append((n, s))
    return title, out


def split_control(lines):
    """Split logical lines into (deck_lines, [control_blocks]) honouring .control/.endc."""
    deck, blocks, cur = [], [], None
    for n, s in lines:
        low = s.lower()
        if cur is None and re.match(r"\.control\b", low):
            cur = []
            continue
        if cur is not None:
            if re.match(r"\.endc\b", low):
                blocks.append(cur)
                cur = None
            else:
                cur.append((n, s))
            continue
        deck.append((n, s))
    if cur is not None:
        blocks.append(cur)  # unterminated: still a control block
    return deck, blocks


def device_family(letter, model_types):
    return letter.lower()


MOS_LEVELS = {"1": "mos1", "2": "mos2", "3": "mos3", "4": "bsim1", "5": "bsim2", "6": "mos6", "7": "bsim3v2",
              "8": "bsim3v3", "9": "mos9", "10": "bsimsoi", "14": "bsim4", "17": "bsimsoi", "44": "ekv",
              "49": "bsim3v3", "54": "bsim4", "55": "bsimsoi", "56": "bsimsoi", "57": "b3soi", "58": "b3soi",
              "68": "hisim2", "73": "hisimhv", "60": "bsimcmg", "72": "bsimbulk", "77": "bsimbulk"}
BJT_LEVELS = {"1": "bjt_gp", "2": "bjt_gp", "4": "vbic", "9": "vbic", "8": "hicum2", "10": "mextram", "504": "mextram"}


def model_family(mtype, level):
    t = mtype.lower()
    lv = (level or "").strip()
    if t in ("nmos", "pmos"):
        return MOS_LEVELS.get(lv, "mos" + (lv or "1"))
    if t == "vdmos" or t in ("nvdmos", "pvdmos"):
        return "vdmos"
    if t in ("npn", "pnp"):
        return BJT_LEVELS.get(lv, "bjt_gp")
    if t == "d":
        return "diode_l%s" % (lv or "1")
    if t in ("njf", "pjf"):
        return "jfet_l%s" % (lv or "1")
    if t in ("nmf", "pmf"):
        return "mes_l%s" % (lv or "1")
    if t in ("nhfet", "phfet"):
        return "hfet"
    if t in ("nmes", "pmes"):
        return "mesa"
    if t in ("sw", "csw"):
        return t
    if t in ("urc", "ltra", "txl", "cpl"):
        return t
    if t in ("r", "c", "l"):
        return "rcl_model"
    if t.startswith(("nbjt", "numd", "numos")):
        return "cider"
    if t.startswith(("d_", "a_")) or t in ("adc_bridge", "dac_bridge", "aswitch", "core", "lcouple", "zener", "hyst",
                                         "gain", "summer", "mult", "divide", "limit", "pwlts", "slew", "filesource"):
        return "xspice"
    return "model_" + t


def scan(text):
    """Static scan of a deck.  Returns a plain dict (JSON-serialisable)."""
    title, lines = logical_lines(text)
    deck, blocks = split_control(lines)
    cards = Counter()
    letters = Counter()
    models = []
    analyses = []
    flags = {}
    problems = []

    def flag(k, why):
        flags.setdefault(k, []).append(why[:120])

    for n, s in deck:
        low = s.lower()
        if low.startswith("."):
            name = re.match(r"\.(\w+)", low)
            name = name.group(1) if name else "?"
            cards[name] += 1
            parts = s.split()
            if name in ANALYSES:
                analyses.append(name)
            if name in ("include", "inc", "read", "hdl", "osdi", "load", "use"):
                flag("external", "L%d %s" % (n, s[:60]))
            elif name in ("lib", "endl"):
                # Only the bounded library resolver accepts section syntax.
                flag("external", "L%d %s" % (n, s[:60]))
            elif name == "model" and len(parts) >= 3:
                mt = re.sub(r"[(].*", "", parts[2]).lower()
                m = re.search(r"\blevel\s*=\s*([\w.]+)", s, re.I)
                lv = m.group(1) if m else ""
                models.append((parts[1], mt, lv, model_family(mt, lv)))
                if mt.startswith(("d_", "a_")) or mt in ("adc_bridge", "dac_bridge", "aswitch"):
                    flag("plugin", "L%d xspice model %s" % (n, mt))
            elif name in ("csparam",):
                flag("control_like", "L%d .csparam" % n)
            elif name in ("system", "shell", "exec", "python"):
                flag("shell", "L%d %s" % (n, s[:60]))
        else:
            c = low[0]
            letters[c] += 1
            if c == "a":
                flag("plugin", "L%d xspice A-device %s" % (n, parts_first(s)))
            if c == "n" and re.search(r"\bosdi|\bdev\b", low):
                flag("plugin", "L%d OSDI N-device" % n)
        if PLUGINISH.search(low):
            flag("plugin", "L%d token %s" % (n, PLUGINISH.search(low).group(0)))
        if low.startswith(".") and SHELLISH.search(low):
            flag("shell", "L%d token %s" % (n, SHELLISH.search(low).group(0)))
        if FILE_ARG.search(s) or QUOTED_PATH.search(s) or BARE_PATH.search(s):
            flag("external", "L%d path-like token: %s" % (n, s[:60]))
        if RANDOM_TOK.search(s):
            flag("random", "L%d %s" % (n, RANDOM_TOK.search(s).group(0)))
    ctrl_cmds = []
    for blk in blocks:
        for n, s in blk:
            ctrl_cmds.append((n, s))
    return dict(title=title.strip()[:100], cards=dict(cards), letters=dict(letters), models=models,
                analyses=analyses, flags=flags, n_control_blocks=len(blocks),
                control_cmds=[c for _, c in ctrl_cmds][:400], n_logical=len(deck))


def parts_first(s):
    return s.split()[0] if s.split() else ""


FLOW_OPEN = {"if", "foreach", "while", "repeat", "dowhile"}
FLOW_MID = {"else", "elseif"}
# commands that never alter the circuit or what an analysis computes (they only post-process / bookkeeping)
NEUTRAL = {"let", "define", "compose", "setplot", "setscale", "unlet", "echo", "print", "plot", "display", "save",
           "listing", "settype", "rusage", "status", "version", "strcmp", "unset", "quit", "exit", "run", "set",
           "destroy", "undefine", "label", "linearize", "fft", "spec", "meas", "wrdata", "write", "gnuplot",
           "hardcopy", "shift", "unalias", "alias", "history", "cd", "pwd", "iplot", "trace", "delete"}
MUTATING_SET_VARS = {"temp", "tnom", "ngbehavior", "rndseed", "ngdebug", "noinit", "numdgt", "units", "badmath",
                     "ng_nomodcheck", "skywaterpdk", "ngbehaviour"}


def translate_control(text):
    """Rewrite a deck whose .control blocks only *launch* plain analyses (+ neutral bookkeeping/assertions).

    Returns (new_text, info) or (None, info).  No command is ever executed.  Rules:
      * analysis commands become dot cards; they must sit at flow depth 0 and carry no `$var` arguments;
      * before the last analysis only NEUTRAL commands (let/define/echo/...) and flow blocks without analyses
        are allowed; anything that could change the circuit (alter, reset, source, shell, set temp=...) rejects it;
      * after the last analysis anything is allowed (it is never run, only the analysis prefix is used)."""
    title, lines = logical_lines(text)
    deck, blocks = split_control(lines)
    info = dict(offending=[], derived=[], has_run=False, n_neutral=0)
    cmds = []
    for blk in blocks:
        for n, s in blk:
            toks = s.split()
            cmds.append((n, toks[0].lower().rstrip(";"), toks[1:], s))
    last = -1
    for i, (n, cmd, args, s) in enumerate(cmds):
        if cmd in CTRL_ANALYSIS or cmd == "run":
            last = i
    derived = []
    depth = 0
    for i, (n, cmd, args, s) in enumerate(cmds):
        if cmd in FLOW_OPEN:
            depth += 1
            if i <= last and any(c[1] in CTRL_ANALYSIS or c[1] == "run" for c in _flow_body(cmds, i)):
                info["offending"].append("L%d analysis inside %s" % (n, cmd))
            continue
        if cmd == "end":
            depth = max(0, depth - 1)
            continue
        if cmd in FLOW_MID:
            continue
        if cmd in CTRL_ANALYSIS:
            if depth:
                continue  # already reported above
            if any("$" in a for a in args):
                info["offending"].append("L%d %s with $variable argument" % (n, cmd))
                continue
            derived.append("." + cmd + (" " + " ".join(args) if args else ""))
        elif cmd == "run":
            info["has_run"] = True
        elif i > last:
            pass                                    # post-analysis logic: never used
        elif cmd in CTRL_OPTION:
            derived.append(".options " + " ".join(args))
        elif cmd == "set":
            names = {re.split(r"[=\s]", a)[0].lower() for a in args if a and not a.startswith(("=", "("))}
            if names & MUTATING_SET_VARS:
                info["offending"].append("L%d set %s" % (n, " ".join(args)[:40]))
        elif cmd in NEUTRAL:
            info["n_neutral"] += 1
        else:
            info["offending"].append("L%d %s" % (n, cmd))
    if info["offending"]:
        return None, info
    out_lines = []
    for n, s in deck:
        low = s.lower()
        m = re.match(r"\.(\w+)", low)
        if m and m.group(1) in CTRL_ANALYSIS and not info["has_run"]:
            continue  # analysis cards only execute on `run`
        out_lines.append(s)
    body = [l for l in out_lines if not re.match(r"\.end\b", l.lower())]
    new = [title] + body + derived + [".end"]
    info["derived"] = derived
    return "\n".join(new) + "\n", info


def _flow_body(cmds, i):
    """Commands lexically inside the flow block opened at index i."""
    depth, out = 0, []
    for j in range(i, len(cmds)):
        c = cmds[j][1]
        if c in FLOW_OPEN:
            depth += 1
        elif c == "end":
            depth -= 1
            if depth == 0:
                break
        if j > i:
            out.append(cmds[j])
    return out


def strip_cards(text, names):
    """Remove whole logical cards whose dot name is in `names` (used only for output-only cards)."""
    names = {n.lower().lstrip(".") for n in names}
    title, lines = logical_lines(text)
    out = [title]
    for n, s in lines:
        m = re.match(r"\.(\w+)", s.lower())
        if m and m.group(1) in names:
            continue
        out.append(s)
    return "\n".join(out) + "\n"
