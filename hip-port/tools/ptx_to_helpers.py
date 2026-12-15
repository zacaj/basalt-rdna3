#!/usr/bin/env python3
"""Rewrite inline PTX in kernel sources to calls of basalt::kernels::* helpers (include/basalt/kernels/ptx_compat.cuh), which hold
the NVIDIA asm and an AMD body.  Handles the common single-instruction forms; anything else is listed and left alone.

    ptx_to_helpers.py [--dry] FILE...
"""
import re, sys

HX = re.compile(r"^0f([0-9A-Fa-f]{8})$")

def match_close(s, i):
    """index of the ')' closing the '(' just before s[i]; skips string and char literals"""
    d, n = 1, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i += 1
            while s[i] != '"':
                i += 2 if s[i] == "\\" else 1
        elif c == "'":
            i += 1
            while s[i] != "'":
                i += 2 if s[i] == "\\" else 1
        elif c == "(":
            d += 1
        elif c == ")":
            d -= 1
            if d == 0:
                return i
        i += 1
    raise ValueError("unbalanced")

def split_top(s, ch):
    out, d, cur, i = [], 0, "", 0
    while i < len(s):
        c = s[i]
        if c == '"':
            j = i + 1
            while s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            cur += s[i:j + 1]; i = j + 1; continue
        if c in "([{": d += 1
        if c in ")]}": d -= 1
        if c == ch and d == 0:
            out.append(cur); cur = ""
        else:
            cur += c
        i += 1
    out.append(cur)
    return out

def string_of(tok):
    return "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', tok)).replace("\\n", "\n").replace("\\t", "\t")

def operand_expr(op):
    m = re.match(r'\s*"[^"]*"\s*\((.*)\)\s*$', op, re.S)
    return m.group(1).strip() if m else op.strip()

def parse_asm(s, start):
    """s[start:] begins with 'asm'; returns (end_index_after_close_paren, text, outs, ins, clobbers) or None"""
    m = re.compile(r"asm\s*(?:volatile\s*)?\(").match(s, start)
    if not m: return None
    close = match_close(s, m.end())
    body = s[m.end():close]
    parts = split_top(body, ":")
    text = string_of(parts[0])
    outs = [operand_expr(o) for o in split_top(parts[1], ",")] if len(parts) > 1 and parts[1].strip() else []
    ins = [operand_expr(o) for o in split_top(parts[2], ",")] if len(parts) > 2 and parts[2].strip() else []
    return close + 1, text, outs, ins, parts

def lit(a, ops):
    """an operand token: %N -> expression, 0fXXXXXXXX -> float literal, number -> itself"""
    a = a.strip()
    m = re.match(r"%(\d+)$", a)
    if m: return ops[int(m.group(1))]
    m = HX.match(a)
    if m: return "__uint_as_float(0x%su)" % m.group(1)
    return a

HELPERS = {
  # name: (outputs, helper)
  "div.approx.ftz.f32": ("div_approx_ftz", 1), "div.rn.f32": ("div_rn", 1), "fma.rn.ftz.f32": ("fma_rn_ftz", 1),
  "ex2.approx.ftz.f32": ("ex2_approx_ftz", 1), "add.ftz.f32": ("add_ftz", 1), "add.rn.ftz.f32": ("add_ftz", 1),
  "mul.rn.ftz.f32": ("mul_ftz", 1), "mul.ftz.f32": ("mul_ftz", 1), "max.ftz.f32": ("max_ieee", 1), "mul.rn.f32": ("mul_ftz", 1), "mul.rn.bf16x2": ("mul_rn_bf16x2", 1), "max.f32": ("max_ieee", 1), "abs.f32": ("abs_ieee", 1), "rcp.approx.ftz.f32": ("rcp_approx_ftz", 1),
  "tanh.approx.f32": ("tanh_approx", 1), "cvt.rn.bf16x2.f32": ("cvt_bf16x2", 1), "sub.ftz.f32": ("sub_ftz", 1),
  "ld.acquire.gpu.global.u32": ("ld_acquire_u32", 1), "ld.relaxed.gpu.global.u64": ("ld_relaxed_u64", 1),
}

def convert(text, outs, ins, clob):
    ops = outs + ins
    t = text.strip().rstrip(";").strip()
    t1 = re.sub(r"\s+", " ", t)
    t1 = re.sub(r"^(ld|st)\.(acquire|release|relaxed)\.gpu\.(u32|u64)\b", r"\1.\2.gpu.global.\3", t1)   # the address space is implied
    t1 = re.sub(r"\s*,\s*", ", ", t1)
    t1 = re.sub(r"\{\s*", "{", t1); t1 = re.sub(r"\s*\}", "}", t1)
    mm = re.match(r"^([a-z0-9_.]+)\s*(.*)$", t1)
    if not mm: return None
    op, rest = mm.group(1), mm.group(2)
    args = [a.strip() for a in rest.split(",")] if rest else []
    if op == "mov.u64" and "%%globaltimer" in t1:
        return "%s = ::basalt::kernels::globaltimer()" % ops[0]
    if op in HELPERS and "{" not in t1 and "[" not in t1.replace("[%", "[%"):
        h, n = HELPERS[op]
        if op.startswith("ld.") : return None
    if op in HELPERS and not op.startswith(("ld.", "st.", "red.")):
        h = HELPERS[op][0]
        a = [lit(x, ops) for x in args]
        if len(outs) != 1 or not re.match(r"%0$", args[0]): return None
        return "%s = ::basalt::kernels::%s(%s)" % (outs[0], h, ", ".join(a[1:]))
    if op == "ld.acquire.gpu.global.u32" or op == "ld.relaxed.gpu.global.u64":
        m = re.match(r"%0, \[%(\d+)\]$", rest)
        if not m: return None
        return "%s = ::basalt::kernels::%s(%s)" % (outs[0], HELPERS[op][0], ops[int(m.group(1))])
    if op in ("st.release.gpu.global.u32", "st.relaxed.gpu.global.u64"):
        m = re.match(r"\[%(\d+)\], %(\d+)$", rest)
        if not m: return None
        h = "st_release_u32" if "release" in op else "st_relaxed_u64"
        return "::basalt::kernels::%s(%s, %s)" % (h, ops[int(m.group(1))], ops[int(m.group(2))])
    if op == "red.release.gpu.global.add.u32":
        m = re.match(r"\[%(\d+)\], (\S+)$", rest)
        if not m: return None
        return "::basalt::kernels::red_release_add_u32(%s, %s)" % (ops[int(m.group(1))], m.group(2))
    if op == "ld.global.nc.v4.u32":
        m = re.match(r"\{%0, %1, %2, %3\}, \[%(\d+)\]$", rest)
        if not m: return None
        return "::basalt::kernels::ld_nc_v4(%s, %s, %s, %s, %s)" % (outs[0], outs[1], outs[2], outs[3], ops[int(m.group(1))])
    m = re.match(r"^cp\.async\.(cg|ca)\.shared\.global$", op)
    if m:
        mm2 = re.match(r"\[%(\d+)\], \[%(\d+)\], (%\d+|\d+)(?:, (%\d+))?$", rest)
        if not mm2: return None
        size = lit(mm2.group(3), ops)
        base = "::basalt::kernels::cp_async<%s, %s>" % (size, "true" if m.group(1) == "cg" else "false")
        if mm2.group(4):
            return "%s(%s, %s, %s)" % (base, ops[int(mm2.group(1))], ops[int(mm2.group(2))], ops[int(mm2.group(4)[1:])])
        return "%s(%s, %s)" % (base, ops[int(mm2.group(1))], ops[int(mm2.group(2))])
    ml = re.match(r"^ldmatrix\.sync\.aligned\.m8n8\.x(2|4)(\.trans)?\.shared\.b16$", op)
    if ml:
        k = int(ml.group(1))
        m4 = re.match(r"^\{(%\d+(?:, %\d+)*)\}, \[%(\d+)\]$", rest)
        if not m4 or len(outs) != k or len(m4.group(1).split(", ")) != k: return None
        return "::basalt::kernels::ldsm_x%d%s(%s, %s)" % (k, "_t" if ml.group(2) else "", ", ".join(outs), ops[int(m4.group(2))])
    if op == "cp.async.commit_group": return "::basalt::kernels::cp_async_commit()"
    if op == "cp.async.wait_all": return "::basalt::kernels::cp_async_wait_all()"
    if op == "cp.async.wait_group":
        return "::basalt::kernels::cp_async_wait<%s>()" % lit(args[0], ops)
    # int8 mma whose C operand is not the D registers (zero or a separate value): D = C first, then the in-place form
    ms = re.match(r"^mma\.sync\.aligned\.m16n8k(16|32)\.row\.col\.s32\.(u8|s8)\.s8\.s32$", op)
    if ms and len(outs) == 4 and all(outs):
        mc = re.match(r"^\{%0, %1, %2, %3\}, \{(%\d+(?:, %\d+)*)\}, \{(%\d+(?:, %\d+)*)\}, \{(%\d+, %\d+, %\d+, %\d+)\}$", rest)
        if mc and mc.group(3) != "%0, %1, %2, %3":
            av = [lit(x, ops) for x in mc.group(1).split(", ")]; bv = [lit(x, ops) for x in mc.group(2).split(", ")]
            cv = [lit(x, ops) for x in mc.group(3).split(", ")]
            kk, sg = ms.group(1), ms.group(2)
            if kk == "32" and len(av) == 4 and len(bv) == 2: nm = "mma_m16n8k32_" + ("u8s8" if sg == "u8" else "s8")
            elif kk == "16" and sg == "s8" and len(av) == 2 and len(bv) == 1: nm = "mma_m16n8k16_s8"
            else: nm = None
            if nm:
                init = ", ".join("%s = %s" % (o, c) for o, c in zip(outs, cv))
                return "(void) (%s), ::basalt::kernels::%s_acc(%s)" % (init, nm, ", ".join(outs + av + bv))
    mm3 = re.match(r"^mma\.sync\.aligned\.m16n8k(16|32)\.row\.col\.(s32\.(u8|s8)\.s8\.s32|f32\.(f16|bf16)\.\4\.f32)$", op)
    if mm3 and len(outs) == 4 and all(o for o in outs):
        kk, kind = mm3.group(1), mm3.group(2)
        if len(ins) != (6 if kk == "32" else 6): return None
        # the template must be D = A.B + D, with C the same registers as D
        if not re.search(r"\{%0,\s*%1,\s*%2,\s*%3\}\s*$", t1): return None
        names = {"s32.u8.s8.s32": "mma_m16n8k32_u8s8", "s32.s8.s8.s32": "mma_m16n8k32_s8", "f32.f16.f16.f32": "mma_m16n8k16_f16",
                 "f32.bf16.bf16.f32": "mma_m16n8k16_bf16"}
        nm = names.get(kind)
        if not nm: return None
        if (kk == "32") != (nm.startswith("mma_m16n8k32")): return None
        return "::basalt::kernels::%s_acc(%s)" % (nm, ", ".join(outs + ins))
    return None

def rewrite(path, dry=False):
    s = open(path).read(); out = []; pos = 0; n = 0; left = []
    for m in re.finditer(r"\basm\b", s):
        if m.start() < pos: continue
        r = parse_asm(s, m.start())
        if not r: continue
        end, text, outs, ins, parts = r
        outs_ok = all(o is not None for o in outs)
        call = convert(text, outs, ins, parts[3] if len(parts) > 3 else "") if outs_ok else None
        if call is None:
            left.append(re.sub(r"\s+", " ", text.strip())[:90]); continue
        out.append(s[pos:m.start()] + call); pos = end; n += 1
    if n and not dry:
        open(path, "w").write("".join(out) + s[pos:])
    return n, left

if __name__ == "__main__":
    dry = "--dry" in sys.argv
    total = 0
    for f in [a for a in sys.argv[1:] if a != "--dry"]:
        n, left = rewrite(f, dry)
        total += n
        if n or left:
            print("%3d rewritten  %3d left   %s" % (n, len(left), f))
            for l in sorted(set(left)): print("        left:", l)
    print("total rewritten:", total)
