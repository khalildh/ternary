"""Compare two Mach-O arm64 object files (MH_OBJECT) part by part: tern's assembler (tern/tc/asm.tern)
against `clang -c` on the same .s (docs/selfhost.md "Track 4: the assembler").

    uv run python scripts/macho_cmp.py a.o b.o [-v]      # exit 0 if equal (and says so), 1 with the differences
    uv run python scripts/macho_cmp.py --dump a.o        # the parsed object, part by part

Parts compared: the header, the load commands (field by field), each section's attributes and contents
(byte for byte, with the first differing offsets), each section's relocations, the symbol table (names,
types, sections, values, in order) and the string table. A part that differs is named with its first
differences; `-v` shows more of them.
"""

import struct
import sys

LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x2
LC_DYSYMTAB = 0xB
LC_BUILD_VERSION = 0x32
RELOC_TYPES = ["UNSIGNED", "SUBTRACTOR", "BRANCH26", "PAGE21", "PAGEOFF12", "GOT_LOAD_PAGE21",
               "GOT_LOAD_PAGEOFF12", "POINTER_TO_GOT", "TLVP_LOAD_PAGE21", "TLVP_LOAD_PAGEOFF12", "ADDEND"]


def parse(data):
    """The object file as a dict: header, commands (list of (name, fields)), sections, relocs, symbols, strtab."""
    magic, cputype, cpusub, filetype, ncmds, sizeofcmds, flags, _ = struct.unpack_from("<IiiIIIII", data, 0)
    if magic != 0xFEEDFACF:
        raise SystemExit("not a 64-bit Mach-O file")
    o = {"header": dict(cputype=cputype, cpusubtype=cpusub, filetype=filetype, ncmds=ncmds, sizeofcmds=sizeofcmds,
                        flags=flags), "commands": [], "sections": [], "symbols": [], "strtab": b""}
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == LC_SEGMENT_64:
            f = struct.unpack_from("<16sQQQQiiII", data, off + 8)
            seg = dict(segname=f[0].rstrip(b"\0").decode(), vmaddr=f[1], vmsize=f[2], fileoff=f[3], filesize=f[4],
                       maxprot=f[5], initprot=f[6], nsects=f[7], flags=f[8])
            o["commands"].append(("LC_SEGMENT_64", seg))
            for k in range(seg["nsects"]):
                s = struct.unpack_from("<16s16sQQIIIIIIII", data, off + 72 + 80 * k)
                sec = dict(sectname=s[0].rstrip(b"\0").decode(), segname=s[1].rstrip(b"\0").decode(), addr=s[2],
                           size=s[3], offset=s[4], align=s[5], reloff=s[6], nreloc=s[7], flags=s[8],
                           reserved1=s[9], reserved2=s[10], reserved3=s[11])
                zerofill = (sec["flags"] & 0xFF) in (1, 12, 18)
                sec["data"] = b"" if zerofill else data[sec["offset"]:sec["offset"] + sec["size"]]
                sec["relocs"] = [reloc(data, sec["reloff"] + 8 * i) for i in range(sec["nreloc"])]
                o["sections"].append(sec)
        elif cmd == LC_SYMTAB:
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", data, off + 8)
            o["commands"].append(("LC_SYMTAB", dict(symoff=symoff, nsyms=nsyms, stroff=stroff, strsize=strsize)))
            o["strtab"] = data[stroff:stroff + strsize]
            for i in range(nsyms):
                strx, ntype, sect, desc, value = struct.unpack_from("<IBBHQ", data, symoff + 16 * i)
                name = data[stroff + strx:data.index(b"\0", stroff + strx)].decode()
                o["symbols"].append(dict(name=name, strx=strx, type=ntype, sect=sect, desc=desc, value=value))
        elif cmd == LC_DYSYMTAB:
            names = ["ilocalsym", "nlocalsym", "iextdefsym", "nextdefsym", "iundefsym", "nundefsym", "tocoff", "ntoc",
                     "modtaboff", "nmodtab", "extrefsymoff", "nextrefsyms", "indirectsymoff", "nindirectsyms",
                     "extreloff", "nextrel", "locreloff", "nlocrel"]
            o["commands"].append(("LC_DYSYMTAB", dict(zip(names, struct.unpack_from("<18I", data, off + 8)))))
        elif cmd == LC_BUILD_VERSION:
            platform, minos, sdk, ntools = struct.unpack_from("<IIII", data, off + 8)
            o["commands"].append(("LC_BUILD_VERSION", dict(platform=platform, minos=minos, sdk=sdk, ntools=ntools,
                                                           cmdsize=size)))
        else:
            o["commands"].append((f"cmd {cmd:#x}", dict(size=size, raw=data[off:off + size].hex())))
        off += size
    o["size"] = len(data)
    return o


def reloc(data, off):
    addr, info = struct.unpack_from("<iI", data, off)
    return dict(address=addr, symbolnum=info & 0xFFFFFF, pcrel=(info >> 24) & 1, length=(info >> 25) & 3,
                extern=(info >> 27) & 1, type=RELOC_TYPES[info >> 28] if info >> 28 < len(RELOC_TYPES) else info >> 28)


def show_reloc(r, syms):
    target = syms[r["symbolnum"]]["name"] if r["extern"] and r["symbolnum"] < len(syms) else f"sect {r['symbolnum']}"
    return f"{r['address']:#08x} {r['type']} pcrel={r['pcrel']} len={r['length']} -> {target}"


def compare(a, b, verbose=False):
    """The list of differences (strings) between two parsed objects."""
    out = []
    many = 20 if verbose else 3

    def fields(what, x, y):
        for k in sorted(set(x) | set(y)):
            if k in ("data", "relocs"):
                continue
            if x.get(k) != y.get(k):
                out.append(f"{what}: {k} {x.get(k)!r} != {y.get(k)!r}")

    fields("header", a["header"], b["header"])
    if [c[0] for c in a["commands"]] != [c[0] for c in b["commands"]]:
        out.append(f"load commands: {[c[0] for c in a['commands']]} != {[c[0] for c in b['commands']]}")
    else:
        for (name, x), (_, y) in zip(a["commands"], b["commands"]):
            fields(name, x, y)
    secs_a = {(s["segname"], s["sectname"]): s for s in a["sections"]}
    secs_b = {(s["segname"], s["sectname"]): s for s in b["sections"]}
    if list(secs_a) != list(secs_b):
        out.append(f"sections: {list(secs_a)} != {list(secs_b)}")
    for key in [k for k in secs_a if k in secs_b]:
        x, y = secs_a[key], secs_b[key]
        name = ",".join(key)
        fields(name, x, y)
        if x["data"] != y["data"]:
            diffs = [i for i in range(min(len(x["data"]), len(y["data"]))) if x["data"][i] != y["data"][i]]
            words = sorted({d & ~3 for d in diffs})
            out.append(f"{name}: contents differ at {len(diffs)} bytes (sizes {len(x['data'])} / {len(y['data'])})"
                       + "".join(f"\n    {w:#08x}: {x['data'][w:w + 4].hex()} != {y['data'][w:w + 4].hex()}"
                                 for w in words[:many]))
        rx = [show_reloc(r, a["symbols"]) for r in x["relocs"]]
        ry = [show_reloc(r, b["symbols"]) for r in y["relocs"]]
        if rx != ry:
            d = [(i, p, q) for i, (p, q) in enumerate(zip(rx, ry)) if p != q]
            out.append(f"{name}: relocations differ ({len(rx)} / {len(ry)})"
                       + "".join(f"\n    #{i}: {p} != {q}" for i, p, q in d[:many]))
    sa = [(s["name"], s["type"], s["sect"], s["desc"], s["value"], s["strx"]) for s in a["symbols"]]
    sb = [(s["name"], s["type"], s["sect"], s["desc"], s["value"], s["strx"]) for s in b["symbols"]]
    if sa != sb:
        d = [(i, p, q) for i, (p, q) in enumerate(zip(sa, sb)) if p != q]
        out.append(f"symbols differ ({len(sa)} / {len(sb)})" + "".join(f"\n    #{i}: {p} != {q}" for i, p, q in d[:many]))
    if a["strtab"] != b["strtab"]:
        out.append(f"string tables differ (sizes {len(a['strtab'])} / {len(b['strtab'])})")
    return out


def dump(o):
    print("header", o["header"])
    for name, f in o["commands"]:
        print(name, f)
    for s in o["sections"]:
        print(f"section {s['segname']},{s['sectname']}", {k: v for k, v in s.items() if k not in ("data", "relocs")})
        for r in s["relocs"]:
            print("   ", show_reloc(r, o["symbols"]))
    for i, s in enumerate(o["symbols"]):
        print(f"sym {i} {s['name']} type={s['type']:#x} sect={s['sect']} desc={s['desc']} value={s['value']:#x} "
              f"strx={s['strx']}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if "--dump" in sys.argv:
        dump(parse(open(args[0], "rb").read()))
        return
    a, b = (parse(open(p, "rb").read()) for p in args)
    diffs = compare(a, b, "-v" in sys.argv)
    raw_equal = open(args[0], "rb").read() == open(args[1], "rb").read()
    if not diffs:
        print("identical files" if raw_equal else "same parts (the files differ elsewhere)")
        return
    print("\n".join(diffs))
    sys.exit(1)


if __name__ == "__main__":
    main()
