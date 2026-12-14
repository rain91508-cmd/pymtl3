"""Post-init wiring fixture driver (PI arm).

Generates + builds postinit_model.PostInitCL and checks,
against the Python model run of the same operations:

  1. generation reports 0 problems;
  2. the engine wires the call: exactly two
     `self.__post_init__()` call sites (one per
     post_init dataclass) against two definitions;
  3. the codon build succeeds;
  4. the padded shape (IEWToCommitReq dual): fresh
     reqs report post_init-sized lists, and the
     up_emit sequence - construct, indexed write into
     slots[tid][lane] and flags[tid], read back -
     matches Python on every matrix point;
  5. the normalization shape (FUOperandReq dual): a
     None info is replaced by a fresh Info() (tag 7),
     an explicit info is preserved (tag 3), and the
     normalized object is live (val writable).

Run: postinit_fixture.py [workdir]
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


def check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} "
          f"want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pi_fixture"
    os.makedirs(work, exist_ok=True)
    eng = os.path.join(work, "engine.codon")
    fields = os.path.join(work, "fields.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + ":" + env.get("PYTHONPATH", "")
    g = subprocess.run(
        [sys.executable, GEN, "--module", "postinit_model",
         "--class", "PostInitCL", "--out", eng,
         "--fields", fields,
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
    check("post_init definitions",
          txt.count("def __post_init__"), 2)
    check("post_init wired call sites",
          txt.count("self.__post_init__()"), 2)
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
    from postinit_model import PostInitCL

    py = PostInitCL()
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
    eng_n_threads = sym("eng_n_threads", I, [I, I, I])
    eng_n_lanes = sym("eng_n_lanes", I, [I, I, I])
    eng_n_flags = sym("eng_n_flags", I, [I, I, I])
    eng_emit_like = sym("eng_emit_like", I, [I, I, I, I, I, I])
    eng_norm_tag = sym("eng_norm_tag", I, [I, I])
    eng_norm_val = sym("eng_norm_val", I, [I])

    h = eng_create()
    eng_reset(h)

    for mt, lanes in ((1, 2), (3, 2), (2, 4), (4, 1)):
        check(f"n_threads({mt},{lanes})",
              eng_n_threads(h, mt, lanes), py.n_threads(mt, lanes))
        check(f"n_lanes({mt},{lanes})",
              eng_n_lanes(h, mt, lanes), py.n_lanes(mt, lanes))
        check(f"n_flags({mt},{lanes})",
              eng_n_flags(h, mt, lanes), py.n_flags(mt, lanes))
    for mt, lanes, tid, lane, v in ((1, 2, 0, 0, 5),
                                    (2, 3, 1, 2, 99),
                                    (3, 2, 2, 1, -5),
                                    (4, 1, 3, 0, 0)):
        check(f"emit_like({mt},{lanes},{tid},{lane},{v})",
              eng_emit_like(h, mt, lanes, tid, lane, v),
              py.emit_like(mt, lanes, tid, lane, v))
    check("norm_tag(None -> Info())", eng_norm_tag(h, 0),
          py.norm_tag(0))
    check("norm_tag(explicit Info)", eng_norm_tag(h, 1),
          py.norm_tag(1))
    check("norm_val(live object)", eng_norm_val(h), py.norm_val())

    print(f"postinit_fixture: {len(FAILS)} failure(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
