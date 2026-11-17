import re, subprocess, pathlib

TEMPLATE = pathlib.Path("plutonium.inp").read_text()
KEFF_RE = re.compile(
    r"final estimated combined.*?keff\s*=\s*([\d.]+)\s+with an estimated standard deviation of\s+([\d.]+)",
    re.S | re.I,
)

def run_mcnp(radius, tag):
    inp = f"run_{tag}.i"
    pathlib.Path(inp).write_text(TEMPLATE.replace("{R}", f"{radius:.5f}"))
    subprocess.run(
        ["mcnp6", f"i={inp}", f"o=run_{tag}.o", f"n=run_{tag}."],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    text = pathlib.Path(f"run_{tag}.o").read_text()
    m = KEFF_RE.search(text)
    if not m:
        raise RuntimeError("k-eff not found in output")
    return float(m.group(1)), float(m.group(2))

def find_critical(r0, r1, target=1.0, max_iter=12):
    k0, s0 = run_mcnp(r0, 0)
    k1, s1 = run_mcnp(r1, 1)
    for i in range(2, max_iter):
        print(f"r={r1:.5f}  k={k1:.5f} +/- {s1:.5f}")
        if abs(k1 - target) < 2 * s1:  # within statistical noise
            return r1, k1, s1
        # secant step
        r2 = r1 + (target - k1) * (r1 - r0) / (k1 - k0)
        r0, k0 = r1, k1
        r1 = r2
        k1, s1 = run_mcnp(r1, i)
    return r1, k1, s1

r, k, s = find_critical(4.9, 4.92)
print(f"Critical radius ~ {r:.4f} cm (k = {k:.5f} +/- {s:.5f})")
