"""Binary/ASCII ngspice raw-file reader (stdlib only). Never executes anything."""
import math
import struct


class RawError(Exception):
    pass


def read_raw(path, max_bytes=400_000_000):
    """Return list of plots: dict(title, plotname, flags, kind, names, types, data)
    data[name] -> list of float|complex (one per point)."""
    with open(path, "rb") as fh:
        blob = fh.read(max_bytes + 1)
    if len(blob) > max_bytes:
        raise RawError("raw file larger than %d bytes" % max_bytes)
    plots = []
    pos = 0
    n = len(blob)
    while pos < n:
        # skip whitespace between plots
        while pos < n and blob[pos] in b" \r\n\t":
            pos += 1
        if pos >= n:
            break
        hdr = {}
        names, types = [], []
        in_vars = False
        mode = None
        while True:
            nl = blob.find(b"\n", pos)
            if nl < 0:
                raise RawError("truncated header")
            line = blob[pos:nl].decode("latin-1")
            pos = nl + 1
            if in_vars:
                if line.startswith(("Binary:", "Values:")):
                    mode = line.split(":")[0]
                    break
                parts = line.split()
                if len(parts) >= 3:
                    names.append(parts[1])
                    types.append(parts[2])
                continue
            if line.startswith("Variables:"):
                in_vars = True
                continue
            if ":" in line:
                k, v = line.split(":", 1)
                hdr[k.strip()] = v.strip()
        nvar = int(hdr["No. Variables"])
        npts = int(hdr["No. Points"])
        flags = hdr.get("Flags", "real").split()
        cplx = "complex" in flags
        if len(names) != nvar:
            raise RawError("variable count mismatch")
        # ngspice emits the same branch name for every terminal of
        # a coupled line. Preserve raw ordering and never interleave columns.
        from collections import Counter
        counts = Counter(names)
        seen = Counter()
        for i, nm in enumerate(names):
            if counts[nm] > 1:
                seen[nm] += 1
                if nm.startswith(("i(y", "i(p", "i(a")) and nm.endswith(")"):
                    names[i] = f"{nm[:-1]}#i{seen[nm]})"
                else:
                    names[i] = f"{nm}#{seen[nm]}"
        if len(set(names)) != nvar:
            raise RawError("ambiguous repeated column names")
        data = {nm: [] for nm in names}
        if mode == "Binary":
            width = 2 if cplx else 1
            rowfmt = "=" + "d" * (nvar * width)
            sz = struct.calcsize(rowfmt)
            need = sz * npts
            if pos + need > n:
                raise RawError("truncated binary payload")
            for vals in struct.iter_unpack(rowfmt, blob[pos:pos + need]):
                if cplx:
                    for i, nm in enumerate(names):
                        data[nm].append(complex(vals[2 * i], vals[2 * i + 1]))
                else:
                    for i, nm in enumerate(names):
                        data[nm].append(vals[i])
            pos += need
        else:
            toks = []
            # ASCII: consume npts blocks
            text_end = n
            body = blob[pos:text_end].decode("latin-1").split("\n")
            li = 0
            for _ in range(npts):
                while li < len(body) and not body[li].strip():
                    li += 1
                first = body[li].split()
                li += 1
                vals = [first[1:]] if len(first) > 1 else []
                got = 0
                row = []
                if len(first) > 1:
                    row.append(first[1])
                while len(row) < nvar:
                    row.append(body[li].split()[0] if not cplx else body[li].split()[0])
                    li += 1
                for i, nm in enumerate(names):
                    t = row[i]
                    if cplx:
                        re_, im_ = t.split(",")
                        data[nm].append(complex(float(re_), float(im_)))
                    else:
                        data[nm].append(float(t))
            pos = n
        plots.append(dict(title=hdr.get("Title", ""), plotname=hdr.get("Plotname", "").strip(),
                          flags=flags, complex=cplx, names=names, types=types,
                          npoints=npts, data=data))
    return plots
