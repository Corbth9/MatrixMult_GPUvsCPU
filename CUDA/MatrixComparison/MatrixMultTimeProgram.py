
import csv
import re
import subprocess
from pathlib import Path
import sys

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent

BUILD_DIR = BASE_DIR / "build"

if getattr(sys, "frozen", False):
    CSV_FILE = Path(sys.executable).resolve().parent / "benchmark_results.csv"
else:
    CSV_FILE = BASE_DIR / "benchmark_results.csv"

MATRIX_SIZES = [32, 64, 256, 512, 1024, 2048, 4096]
TILE_SIZES = [8, 16, 32]

results = []

def run_program(command, expected_label):
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    print(completed.stdout, end="")

    match = re.search(
        rf"{re.escape(expected_label)}:\s*([\d.]+)\s*ms",
        completed.stdout,
    )

    if not match:
        raise RuntimeError(
            f"Could not find '{expected_label}: ... ms' "
            f"in output:\n{completed.stdout}"
        )

    return float(match.group(1))


for n in MATRIX_SIZES:
    for tile in TILE_SIZES:
        print(f"\n=== N={n}, TILE={tile} ===")

        cpu_exe = BUILD_DIR / f"cpu_{n}.exe"
        gpu_exe = BUILD_DIR / f"gpu_{n}_{tile}.exe"

        # # Compile CPU program
        # if not cpu_exe.exists():
        #     subprocess.run([
        #         "cl",
        #         "/O2",
        #         "/EHsc",
        #         f"/DN={n}",
        #         CPU_SOURCE,
        #         f"/Fe:{cpu_exe}",
        #     ], check=True
        #     )

        # # Compile CUDA program
        # if not gpu_exe.exists():
        #     subprocess.run(
        #         [
        #             "nvcc",
        #             "-O3",
        #             f"-DN={n}",
        #             f"-DTILE={tile}",
        #             GPU_SOURCE,
        #             "-o",
        #             str(gpu_exe),
        #         ],
        #         check=True,
        #     )

        # Run each calculation and capture its internal timer
        cpu_ms = run_program(
            [str(cpu_exe.resolve())],
            "CPU time",
        )

        gpu_ms = run_program(
            [str(gpu_exe.resolve())],
            "GPU kernel time",
        )

        speedup = cpu_ms / gpu_ms if gpu_ms > 0 else None

        results.append({
            "N": n,
            "TILE": tile,
            "CPU_ms": cpu_ms,
            "GPU_kernel_ms": gpu_ms,
            "Speedup": speedup,
        })

        print(f"Speedup: {speedup:.2f}x" if speedup else "Speedup: N/A")


with CSV_FILE.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "N",
            "TILE",
            "CPU_ms",
            "GPU_kernel_ms",
            "Speedup",
        ],
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nAll results saved to: {CSV_FILE.resolve()}")
