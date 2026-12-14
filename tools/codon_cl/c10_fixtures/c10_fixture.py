"""C10 fixture driver: the two cycle-10 translator arms.

Generates + builds c10_model.ProbeCL and checks, against
the Python model run of the same operations:

  1. generation reports 0 problems;
  2. the engine text carries NO verbatim (1 << 64) - 1
     (arm (a) folded every k = 64 site to the all-ones
     constant), the (1 << 32) - 1 control stays verbatim,
     Snap.op_class is generated Optional[str] (the widening
     reproduced), and the membership tests are lowered to
     == or-chains (no `op_class in (` remains);
  3. the codon build succeeds;
  4. masked / mispredict / next_pc / low32 agree with the
     Python model as BIT PATTERNS on values that expose
     the collapse (targets with bit patterns the 0-mask
     would erase, an overflowing pc + imm). Bit patterns,
     not values: the k = 64 fold is bit-pattern-faithful
     only - Python's x & ((1 << 64) - 1) is the unsigned
     x mod 2**64, while the compiled int64 holding the
     same bits is negative for high-bit patterns. A
     by-value comparison would fail on exactly the
     high-bit cases that matter and pass vacuously on
     low-bit ones, so both sides are compared through
     & MASK, with high-bit operands in the matrix;
  5. the wide control: an Int[128] carrier masked with
     (1 << 64) - 1 and (1 << 128) - 1 generates clean
     (the arm's k > 64 ERROR is plain-int only) and the
     engine text carries the wrap-path Int[128](...)
     forms on the wide lines, never an & -1 fold (the
     arm did not intercept the wide operand). Value
     checks for the wide methods are deliberately NOT
     made: wide constants reach the engine through
     _int_wrap's limb literals, which carry a separate
     probe-proven defect (limb literals >= 2**63 are
     parsed by Codon as wrapped int64s and sign-extend)
     - named in the C10 record section 5, priced outside
     this landing;
  6. stamp + is_branch / not_branch agree with the Python
     model over the stamp matrix (int producer, str field,
     default), including both branch classes and two
     non-branch classes.

Run: c10_fixture.py [workdir]
Exit status 0 = all checks pass.
"""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.expanduser(
    "~/gem5/pymtl3_submodule/tools/codon_cl/gen_engine.py")
CODON = "/Local/chenpeng/codon-test/codon/bin/codon"
FAILS = []
MASK = (1 << 64) - 1


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/c10_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "c10_model",
         "--class", "ProbeCL", "--out", eng, "--fields", fields,
         "--report", os.path.join(work, "report.txt"),
         "--map", os.path.join(work, "map.json")],
        capture_output=True, text=True, env=env, cwd=work)
    rep = open(os.path.join(work, "report.txt")).read()
    check("generation 0 problems", "0 problem(s)" in rep, True)
    if g.returncode != 0 or "0 problem(s)" not in rep:
        print(rep[:3000])
        print(g.stdout[-1500:], g.stderr[-1500:])
        return 1
    txt = open(eng).read()
    check("no verbatim (1 << 64) - 1", "(1 << 64)" in txt, False)
    check("all-ones fold present", "& -1" in txt, True)
    check("(1 << 32) control verbatim",
          "(1 << 32) - 1" in txt, True)
    check("op_class widened to Optional[str]",
          "op_class: Optional[str]" in txt, True)
    check("membership lowered (no op_class in)",
          "op_class in (" in txt, False)
    check("membership lowered (== chain present)",
          "op_class ==" in txt, True)
    check("load_wide hi not widened to limbs",
          "hi_w0" in txt, False)
    check("wide mask64 via wrap path (not folded)",
          "& Int[128](18446744073709551615)" in txt, True)
    check("wide mask128 via wrap path (not folded)",
          "Int[128](18446744073709551615) << Int[128](64)"
          in txt, True)
    so = os.path.join(work, "engine.so")
    b = subprocess.run([CODON, "build", "-release", "-o", so, eng],
                       capture_output=True, text=True, cwd=work)
    check("codon build", b.returncode, 0)
    if b.returncode != 0:
        print(b.stdout[-2500:], b.stderr[-2500:])
        return 1

    # ---------- Python reference ----------
    sys.path.insert(0, HERE)
    from pymtl3 import DefaultPassGroup
    from c10_model import ProbeCL

    py = ProbeCL()
    py.apply(DefaultPassGroup())
    py.sim_reset()

    # ---------- compiled side ----------
    lib = ctypes.CDLL(so)
    I = ctypes.c_int64

    def sym(name, restype, argtypes):
        f = getattr(lib, name)
        f.restype = restype
        f.argtypes = argtypes
        return f

    eng_create = sym("eng_create", I, [])
    eng_reset = sym("eng_reset", None, [I])
    eng_masked = sym("eng_masked", I, [I, I])
    eng_mispredict = sym("eng_mispredict", I, [I, I, I])
    eng_next_pc = sym("eng_next_pc", I, [I, I, I])
    eng_low32 = sym("eng_low32", I, [I, I])
    eng_load_rec = sym("eng_load_rec", None, [I, I, I, I])
    eng_stamp = sym("eng_stamp", None, [I])
    eng_is_branch = sym("eng_is_branch", I, [I])
    eng_not_branch = sym("eng_not_branch", I, [I])

    h = eng_create()
    eng_reset(h)

    def s64(v):
        """A Python int holding an int64 bit pattern, as the
        value the compiled side receives through c_int64."""
        return v - (1 << 64) if v >= (1 << 63) else v

    for v in (0x80000050, 0x80000004, 0, 0xFFFFFFFFFFFFFFFF,
              0xDEADBEEF12345678):
        check(f"masked({v:#x})",
              eng_masked(h, s64(v)) & MASK,
              py.masked(v) & MASK)
    for a, p in ((0x80000050, 0x80000004), (0x80000050, 0x80000050),
                 (0xFFFFFFFFFFFFFFFF, 0), (0, 0),
                 (0x80000050, 0x50)):
        check(f"mispredict({a:#x},{p:#x})",
              bool(eng_mispredict(h, s64(a), s64(p))),
              bool(py.mispredict(a, p)))
    for pc, imm in ((0x80000000, 0x50), (0x7FFFFFFFFFFFFFFF, 0x10),
                    (0x80000040, 0x60)):
        check(f"next_pc({pc:#x},{imm:#x})",
              eng_next_pc(h, s64(pc), imm) & MASK,
              py.next_pc(pc, imm) & MASK)
    for v in (0xDEADBEEF12345678, 0xFFFFFFFFFFFFFFFF):
        check(f"low32({v:#x})",
              eng_low32(h, s64(v)) & MASK, py.low32(v) & MASK)

    # wide control: generation + engine text only (see
    # the docstring, item 5) - no value checks by design.

    # stamp matrix: (has_int, int_val, str_code, label)
    for has_int, int_val, str_code, label in (
            (1, 0, 0, "int producer -> NoOp"),
            (1, 1, 0, "int producer -> IntAlu"),
            (0, 0, 1, "str field -> CondBranch"),
            (0, 0, 3, "str field -> DirectBranch"),
            (0, 0, 2, "str field -> IntAlu"),
            (0, 0, 0, "default -> NoOp")):
        eng_load_rec(h, 1 if has_int else 0, int_val, str_code)
        eng_stamp(h)
        py.load_rec(has_int=bool(has_int), int_val=int_val,
                    str_code=str_code)
        py.stamp()
        check(f"is_branch[{label}]",
              bool(eng_is_branch(h)), bool(py.is_branch()))
        check(f"not_branch[{label}]",
              bool(eng_not_branch(h)), bool(py.not_branch()))

    print(f"c10_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
