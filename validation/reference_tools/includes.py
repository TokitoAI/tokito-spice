"""Bounded expansion of trusted upstream .include and .lib file section cards."""
import hashlib
import re
from pathlib import Path

from . import spicetext

MAX_BYTES = 1024 * 1024
MAX_FILES = 128
MAX_DEPTH = 16
PATH = r"""(['"]?)([a-z0-9_./+\-]+)\1"""
SECTION = r"([a-z0-9_+.-]+)"
COMMENT = r"\s*(?:[;$].*)?"
INCLUDE = re.compile(r"\s*\.(?:inc|include)\s+" + PATH + COMMENT, re.I)
SELECT = re.compile(r"\s*\.lib\s+" + PATH + r"\s+" + SECTION + COMMENT, re.I)
BEGIN = re.compile(r"\s*\.lib\s+" + SECTION + COMMENT, re.I)
END = re.compile(r"\s*\.endl(?:\s+" + SECTION + r")?" + COMMENT, re.I)
DIRECTIVE = re.compile(r"\s*\.(?:inc|lib|endl)", re.I)


def confined(path, root):
    """Reject links even when they resolve back into the checkout."""
    root = Path(root).absolute()
    if root.is_symlink():
        raise ValueError("Symlink at upstream root")
    here = root
    for part in Path(path).absolute().relative_to(root).parts:
        if part == "..":
            if here == root:
                raise ValueError("Include outside source tree")
            here = here.parent
        else:
            here = here / part
            if here.is_symlink():
                raise ValueError("Symlink in upstream input")
    return here


def _validate_native(lines):
    # ngspice reads whole libraries before selecting. Check every section,
    # including unused ones. Resolved file directives are already accounted for.
    text = "Library input\n" + "\n".join(lines)
    scan = spicetext.scan(text)
    if scan["n_control_blocks"] or {"external", "shell", "plugin"} & scan["flags"].keys():
        raise ValueError("Unsafe library input")
    allowed = set(spicetext.ANALYSES + spicetext.OUTPUT_CARDS)
    allowed.update("end model subckt ends global param func option options temp ic nodeset if elseif else endif".split())
    for line in lines:
        card = line.strip().lower()
        if not card or card.startswith("*"):
            continue
        if card.startswith(".") and card.split()[0][1:] not in allowed:
            raise ValueError("Unsupported directive in library input")
        if card.startswith((".print", ".plot", ".meas", ".probe")) and ">" in card:
            raise ValueError("Output redirection in library input")
        if re.search(r"[\x00`\\]|\b(?:write|wrdata|shell|source|exec|hardcopy|osdi|codemodel)\b|"
                     r"\b(?:file|filename|rootfile|input_file|output_file|outfile|rawfile|logfile|cideric)\s*=|>>", card):
            raise ValueError("Unsafe library command or file access")


def flatten(path, text, root, *, reference=None, manifest=None):
    """Expand at the call site. For library cases retain native reference files.

    The reference gets complete sections, with only dependency filenames
    replaced by private flat names. Never use an input path as an output name.
    """
    root = Path(root).absolute()
    path = confined(path, root)
    docs = {}
    sizes = {}
    native = {}
    checks = []
    inputs = []
    selections = []
    remaining = MAX_BYTES
    references = 0

    def load(source, depth):
        nonlocal remaining, references
        if source in docs:
            return docs[source][0]
        if depth > MAX_DEPTH or len(docs) >= MAX_FILES:
            raise ValueError("Include depth or file budget exceeded")
        if source == path:
            raw = text.encode()
            content = text
            alias = "reference.cir"
        else:
            if not source.is_file() or source.stat().st_size > remaining:
                raise ValueError("Include missing or over budget")
            with source.open("rb") as f:
                raw = f.read(remaining + 1)
            content = raw.decode("utf-8-sig")
            alias = f"input{len(docs)}.lib"
        remaining -= len(raw)
        if remaining < 0:
            raise ValueError("Include byte budget exceeded")
        sizes[source] = len(raw)
        blocks = {None: []}
        docs[source] = (alias, blocks)
        rel = source.relative_to(root).as_posix()
        entry = dict(path=rel, staged=alias)
        inputs.append(entry)
        if source != path:
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
        section = None
        staged, check = [], []
        for index, line in enumerate(content.splitlines()):
            # ngspice treats *# as a control command even outside .control.
            if line.lstrip().startswith("*#"):
                raise ValueError("Embedded command in input")
            if source == path and index == 0:
                staged.append(line)
                blocks[None].append(line)
                continue
            select = SELECT.fullmatch(line)
            match = select or INCLUDE.fullmatch(line)
            if match:
                references += 1
                if references >= MAX_FILES:
                    raise ValueError("Include reference budget exceeded")
                name = Path(match[2])
                if name.is_absolute():
                    raise ValueError("Absolute include path")
                target = confined(source.parent / name, root)
                if target == path:
                    raise ValueError("Include cycle through root deck")
                key = select[3].lower() if select else None
                blocks[section].append((target, key))
                if select:
                    selections.append(dict(source=rel, line=index + 1,
                                           path=target.relative_to(root).as_posix(), section=key))
                dep = load(target, depth + 1)
                staged.append(line[:match.start(2)] + dep + line[match.end(2):])
                continue
            staged.append(line)
            begin = BEGIN.fullmatch(line)
            end = END.fullmatch(line)
            if begin:
                key = begin[1].lower()
                if source == path or section is not None or key in blocks:
                    raise ValueError("Nested or duplicate library definition")
                section = key
                blocks[key] = []
            elif end:
                if section is None or (end[1] and end[1].lower() != section):
                    raise ValueError("Unmatched .endl")
                section = None
            elif DIRECTIVE.match(line):
                raise ValueError("Unsupported include or library syntax")
            else:
                blocks[section].append(line)
                check.append(line)
        if section is not None:
            raise ValueError("Unterminated library section")
        checks.append(check)
        native[alias] = "\n".join(staged) + "\n"
        entry["staged_sha256"] = hashlib.sha256(native[alias].encode()).hexdigest()
        return alias

    load(path, 0)
    if selections:
        for lines in checks:
            _validate_native(lines)
        if sum(len(s.encode()) for s in native.values()) > MAX_BYTES:
            raise ValueError("Staged library budget exceeded")

    # Count repeated expansions too. Selecting another section of the
    # same library is legal, as is selecting it again in a sibling subckt.
    remaining = MAX_BYTES
    files = MAX_FILES

    def expand(source, section, parents):
        nonlocal remaining, files
        identity = (source, section)
        if identity in parents or len(parents) > MAX_DEPTH:
            raise ValueError("Include cycle or excessive depth")
        files -= 1
        remaining -= sizes[source]
        if remaining < 0 or files < 0:
            raise ValueError("Include budget exceeded")
        blocks = docs[source][1]
        if section not in blocks or (section is None and len(blocks) != 1):
            raise ValueError(f"Missing or ambiguous library section {section}")
        for item in blocks[section]:
            if isinstance(item, str):
                yield item
            else:
                yield from expand(*item, parents + (identity,))

    candidate = "\n".join(expand(path, None, ())) + "\n"
    if len(candidate.encode()) > MAX_BYTES:
        raise ValueError("Expanded include byte budget exceeded")
    if selections:
        if reference is not None:
            reference.update(native)
        if manifest is not None:
            manifest.update(inputs=inputs, selections=selections)
    return candidate
