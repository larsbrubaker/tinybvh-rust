"""Refresh the native README comparison or check its source fingerprint in CI."""
import ast
import datetime
import hashlib
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

os.chdir(Path(__file__).resolve().parents[1])
readme = Path("README.md")
start, end = "<!-- timings -->", "<!-- /timings -->"


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def fingerprint():
    digest = hashlib.sha256()
    for file in sorted([*Path("src").rglob("*.rs"), *Path("benches").glob("*.rs"),
                        *Path("benches").glob("*.cpp"), Path("Cargo.toml"), Path(__file__)]):
        digest.update(file.read_bytes())
    digest.update(output("git", "-C", "cpp-reference", "rev-parse", "HEAD").encode())
    return digest.hexdigest()[:16]


def measure(packed):
    env = dict(os.environ, NATIVE_CPP="1", RUSTFLAGS="-C target-cpu=native")
    env.pop("PACKED", None)
    if packed:
        env["PACKED"] = "1"
    raw = output("cargo", "bench", "--bench", "compare", env=env)
    print(raw)
    times = {}
    for line in raw.splitlines():
        match = re.fullmatch(r"(f32|f64)\s+(\d+) workers \| C\+\+ (\[.*?\]) Rust (\[.*?\]) ratio .*? \| (.*)", line)
        if not match:
            continue
        precision, count, cpp, rust, differences = match.groups()
        layouts = 4 if precision == "f32" else 2
        if differences != (f"differences {[[0, 0, 0]] * (layouts + 2)}" if packed else "0 hit differences"):
            raise SystemExit(f"Reference differences for {precision}, {count} workers. README unchanged.")
        values = list(zip(ast.literal_eval(cpp), ast.literal_eval(rust)))
        if len(values) != (3 * layouts + 8 if packed else 17) or min(min(pair) for pair in values) <= 0:
            raise SystemExit("Unusable benchmark timings")
        times[int(count), precision] = values
    return times


def table(times, count):
    rows = ["| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    names = ["Build", "Closest hit", "Occlusion", "Convert to MBVH4", "Convert to MBVH8",
             "Optimize", "Spatial HQ build", "Refit", "Fit leaves", "Compact", "Verbose refit",
             "MBVH4 refit", "MBVH8 refit", "Full sweep build", "H-PLOC build",
             "Binned build with presplitting", "Binned build"] + [f"BVH{n} CPU {op}" for n in (4, 8)
             for op in ("build", "closest hit", "occlusion", "closest hit with opacity", "occlusion with opacity", "refit", "optimize")]
    names.extend(["DOBB build", "DOBB closest hit", "DOBB occlusion"])
    names.extend(["Bonsai HQ build", "Bonsai HQ closest hit", "Bonsai HQ occlusion"])
    for i, name in enumerate(names):
        row = f"| {name} |"
        for precision in ("f32", "f64"):
            if precision == "f64" and name.startswith(("DOBB", "Bonsai HQ")):
                row += " — | — | — |"
                continue
            cpp, rust = times[count, precision][i]
            row += f" {cpp:.2f} | {rust:.2f} | {rust / cpp:.2f}× |"
        rows.append(row)
    return "\n".join(rows)


def main():
    before, rest = readme.read_text().split(start)
    old, after = rest.split(end)
    marker = f"<!-- benchmark sources {fingerprint()} -->"
    if sys.argv[1:] == ["--check"]:
        if marker not in old:
            raise SystemExit("Benchmark inputs changed. Run python3 benches/readme.py on the reference machine.")
        return
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python3 benches/readme.py [--check]")
    # Repeat the complete comparison so a brief burst of other CPU work
    # during either language's run does not dominate the published results.
    def repeated(packed):
        runs = [measure(packed) for _ in range(3)]
        if any(run.keys() != runs[0].keys() for run in runs):
            raise SystemExit("Available CPU count changed during the comparison.")
        return {key: [tuple(map(statistics.median, zip(*pairs)))
                      for pairs in zip(*(run[key] for run in runs))]
                for key in runs[0]}

    times, packed = repeated(False), repeated(True)
    count = max(n for n, _ in times)
    if count <= 1 or times.keys() != packed.keys():
        raise SystemExit("Both serial and parallel measurements are required.")
    for key, entries in times.items():
        entries.extend(packed[key])
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        # Sandboxed macOS processes can run the benchmark even when the
        # optional model query is denied. Keep the measured platform below.
        try:
            cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
        except (OSError, subprocess.CalledProcessError):
            cpu = "CPU model unavailable"
    rust = output("rustc", "--version").split()[1]
    cpp = output(os.getenv("CXX", "c++"), "--version").splitlines()[0].split(" (")[0]
    date = datetime.date.today().isoformat()
    body = f"""
{marker}
**{cpu} · {platform.system()} {platform.machine()} · {count} workers**

{date} · Rust {rust} · {cpp}

{table(times, count)}

<details>
<summary>Single-thread timings on the same machine</summary>

{table(times, 1)}

</details>

"""
    readme.write_text(before + start + body + end + after)


if __name__ == "__main__":
    main()
