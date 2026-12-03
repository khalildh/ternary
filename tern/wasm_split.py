"""Bound translated C function size before browser JIT compilation.

Only the compiler's generated `tw_` functions are accepted. Registers and stack
already live outside C locals. Carry NZCV explicitly across local chunk edges;
ordinary Tern calls/returns still use the original dispatcher and resume IDs.
"""
import re

FUNCTION = re.compile(r"^U (tw_\w+)\(U e_\) \{[^\n]*\n(.*?)^\}", re.M | re.S)
LABEL = re.compile(r"^(F_|L_\w+):;?\s*$", re.M)
GOTO = re.compile(r"\bgoto (F_|L_\w+);")
TAG = "((U)0x7e58 << 48)"


def split_function(name, original, budget):
    marker = "F_:\n"
    if marker not in original:
        raise ValueError(f"missing translated entry: {name}")
    prologue, body = original.split(marker, 1)
    body = marker + body
    labels = list(LABEL.finditer(body))
    ids = {m[1]: i for i, m in enumerate(labels)}
    if len(ids) != len(labels) or not labels or labels[0][1] != "F_":
        raise ValueError(f"invalid translated labels: {name}")
    entries = re.findall(r"case (\d+): goto (L_\w+);", prologue)
    chunks, current, size = [], [], 0
    for i, label in enumerate(labels):
        block = body[label.start():labels[i+1].start() if i+1 < len(labels) else len(body)]
        if current and size + len(block) > budget:
            chunks.append(current)
            current, size = [], 0
        current.append((label[1], block))
        size += len(block)
    if current:
        chunks.append(current)
    if len(chunks) < 2:
        return None
    owners = {label: i for i, chunk in enumerate(chunks) for label, _ in chunk}

    def edge(label):
        return ("{ flags[0]=fN; flags[1]=fZ; flags[2]=fC; flags[3]=fV; "
                f"return {TAG} | {ids[label]}; }}")

    out = []
    for i, chunk in enumerate(chunks):
        out += [f"static __attribute__((noinline)) U {name}_part{i}(U entry, int *flags) {{",
                "    int fN=flags[0], fZ=flags[1], fC=flags[2], fV=flags[3];",
                "    (void)fN; (void)fZ; (void)fC; (void)fV;",
                "    switch (entry) {"]
        out += [f"    case {ids[label]}: goto {label};" for label, _ in chunk]
        out += ["    default: rt_wasm_bad_call((I)entry); return 0;", "    }"]
        for _, block in chunk:
            def jump(m):
                target = m[1]
                if target not in owners:
                    raise ValueError(f"unknown translated target {name}: {target}")
                return m[0] if owners[target] == i else edge(target)
            out.append(GOTO.sub(jump, block))
        if i+1 < len(chunks):
            out.append("    " + edge(chunks[i+1][0][0]))
        out.append("}")
    out += [f"U {name}(U e_) {{",
            f"    int flags[4] = {{0,0,0,0}}; U next={TAG};"]
    # Resume IDs are usually dense multiples of 16 plus one. A switch over
    # thousands of sparse-looking 64-bit IDs itself becomes a huge JIT body.
    ordered = sorted((int(sid), ids[label]) for sid, label in entries)
    if ordered:
        low, high = ordered[0][0], ordered[-1][0]
        if any(sid % 16 != 1 for sid, _ in ordered):
            raise ValueError(f"invalid translated resume ID: {name}")
        if (high-low)//16+1 <= 4*len(ordered):
            values = [0]*((high-low)//16+1)
            for sid, label in ordered:
                values[(sid-low)//16] = label+1
            out += ["    static const unsigned resumes[] = {" + ",".join(map(str, values)) + "};",
                    "    if (e_) {",
                    f"        if ((e_ & 15) != 1 || e_ < {low} || e_ > {high}) {{ rt_wasm_bad_call((I)e_); return 0; }}",
                    f"        U label=resumes[(e_-{low}) >> 4];",
                    "        if (!label) { rt_wasm_bad_call((I)e_); return 0; }",
                    f"        next={TAG} | (label-1);", "    }"]
        else:
            out += ["    static const U resumes[][2] = {" +
                    ",".join(f"{{{sid},{label}}}" for sid, label in ordered) + "};",
                    "    if (e_) {",
                    f"        U lo=0, hi={len(ordered)};",
                    "        while (lo < hi) { U mid=lo+(hi-lo)/2; if (resumes[mid][0] < e_) lo=mid+1; else hi=mid; }",
                    f"        if (lo == {len(ordered)} || resumes[lo][0] != e_) {{ rt_wasm_bad_call((I)e_); return 0; }}",
                    f"        next={TAG} | resumes[lo][1];", "    }"]
    else:
        out += ["    if (e_) { rt_wasm_bad_call((I)e_); return 0; }"]
    out += [
            "    static U (*const parts[])(U, int*) = {" +
            ",".join(f"{name}_part{i}" for i in range(len(chunks))) + "};",
            "    static const unsigned owners[] = {" +
            ",".join(str(owners[m[1]]) for m in labels) + "};",
            "    while ((next >> 48) == 0x7e58) {",
            "        U label=next & 0xffffffffffffULL;",
            f"        if (label >= {len(labels)}) {{ rt_wasm_bad_call((I)next); return 0; }}",
            "        next=parts[owners[label]](label, flags);",
            "    }",
            "    return next;", "}"]
    return "\n".join(out)


def split_units(files, budget):
    if not 1024 <= budget <= 1048576:
        raise ValueError("TERN_WASM_SPLIT_BYTES must be 1024..1048576 (or 0 to disable)")
    def replace(m):
        if len(m[0]) <= budget:
            return m[0]
        return split_function(m[1], m[2], budget) or m[0]
    return [(name, FUNCTION.sub(replace, text)) for name, text in files]
