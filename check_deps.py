import subprocess
import sys

IGNORED = ("requires pyside6, which is not installed",)


def main():
    cmd = sys.argv[1:] or [sys.executable, "-m", "pip", "check"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()]
    bad = [ln for ln in lines if " requires " in ln and not any(i in ln.lower() for i in IGNORED)]
    bad += [ln for ln in lines if " has requirement " in ln or "incompatible" in ln.lower()]
    for ln in bad:
        print(ln)
    if bad:
        sys.exit(1)
    print("Dependencies OK")


if __name__ == "__main__":
    main()
