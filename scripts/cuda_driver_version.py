"""Read the CUDA driver capability from the nvidia-smi summary without a context."""

import argparse
import re
import subprocess


def driver_version(summary: str) -> str:
    # Match both headers understood by tritium-cli's nvml_probe. Count labels
    # before extracting the value so a malformed duplicate cannot be ignored.
    label = r"\bCUDA (?:UMD )?Version:"
    if len(re.findall(label, summary)) != 1:
        raise ValueError("expected one CUDA driver version label in nvidia-smi")
    match = re.search(
        rf"^[ \t]*\|?[ \t]*NVIDIA-SMI[ \t]+[^\n|]*{label}[ \t]*"
        r"([1-9][0-9]*\.[0-9]{1,2})(?:\.0)?[ \t]*\|?[ \t]*$",
        summary,
        re.MULTILINE,
    )
    if not match:
        raise ValueError("invalid CUDA driver version in nvidia-smi")
    return match[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-major", type=int)
    args = parser.parse_args()
    try:
        version = driver_version(
            subprocess.check_output(["nvidia-smi"], text=True, timeout=10)
        )
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"nvidia-smi probe failed: {error}") from error
    major = version.partition(".")[0]
    if args.require_major is not None and major != str(args.require_major):
        raise SystemExit(
            f"expected CUDA {args.require_major}.x driver capability, got {version}"
        )
    print(version)
