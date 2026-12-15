#!/usr/bin/env python3
"""asm_amd.py FILE:LINE [--with 'AMD CODE'] [--why TEXT]
Wraps the inline asm statement containing LINE:  #if AMD ... #else <original> #endif.
Without --with the AMD body is __builtin_trap() (a Blackwell-only instruction that no AMD path reaches); with --with it is the
given statement(s), which replace the asm."""
import re, sys

def find_stmt(lines, ln):
    i = ln - 1
    while i >= 0 and not re.search(r"\basm(\s+volatile|\s+__volatile__)?\s*\(", lines[i]):
        i -= 1
    if i < 0: raise SystemExit("no asm before line %d" % ln)
    depth, started, j, instr = 0, False, i, False
    k0 = re.search(r"\basm", lines[i]).start()
    while j < len(lines):
        txt = lines[j][k0:] if j == i else lines[j]
        esc = False
        for ch in txt:
            if instr:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': instr = False
                continue
            if ch == '"': instr = True
            elif ch == "(": depth += 1; started = True
            elif ch == ")":
                depth -= 1
        if started and depth == 0: return i, j
        j += 1
    raise SystemExit("unterminated asm")

def wrap(path, ln, amd=None, why=""):
    lines = open(path).read().split("\n")
    i, j = find_stmt(lines, ln)
    if i > 0 and "__HIP_PLATFORM_AMD__" in lines[i - 1]: return False
    if lines[i][:re.search(r"\basm", lines[i]).start()].strip(): return None   # code before the asm on its line: by hand
    ind = re.match(r"\s*", lines[i]).group(0)
    body = [ind + "    " + l for l in (amd.split("\n") if amd else ["__builtin_trap();   // " + (why or "an instruction AMD has no form of; no AMD path reaches it")])]
    new = ["#if defined(__HIP_PLATFORM_AMD__)"] + body + ["#else"] + lines[i:j + 1] + ["#endif"]
    lines[i:j + 1] = new
    open(path, "w").write("\n".join(lines))
    return True

if __name__ == "__main__":
    a = sys.argv[1:]
    loc = a[0]; f, n = loc.rsplit(":", 1)
    amd = a[a.index("--with") + 1] if "--with" in a else None
    why = a[a.index("--why") + 1] if "--why" in a else ""
    r = wrap(f, int(n), amd, why); print(("wrapped " if r else "BY HAND " if r is None else "already ") + loc)
