"""Immutable source, selected reference and cache-manifest provenance."""
import argparse
import json
from mechanism import HERE, FORMAL, C, OUTPUT, run_path


def payload():
    C.verify_freeze()
    paths = list(HERE.glob("*.py")) + list(HERE.glob("*.sh"))
    paths += [HERE / "PREREG.md", HERE / "DEEPSEEK_HANDOFF.md"]
    paths += [FORMAL / "FREEZE.json", FORMAL / "FREEZE_SELECTED.json"]
    # Include every dependency covered by the existing formal freeze.
    paths += [C.ROOT / p for p in json.loads((FORMAL / "FREEZE.json").read_text())]
    for seed in C.SEEDS:
        paths += [C.seed_cache(seed) / n for n in ("manifest.json", "teacher_dev.json")]
        for folder in (run_path("full", seed), C.run_dir("backbone", seed)):
            paths += [folder / n for n in ("manifest.json", "selected.pt", "selected_dev.json")]
        manifest = json.loads((C.seed_cache(seed) / "manifest.json").read_text())
        teacher = C.run_dir("backbone", seed) / "selected.pt"
        if manifest["teacher_sha256"] != C.sha(teacher):
            raise RuntimeError("cache/teacher binding mismatch")
        ref = json.loads((run_path("full", seed) / "manifest.json").read_text())
        if ref["checkpoint_sha256"] != C.sha(run_path("full", seed) / "selected.pt"):
            raise RuntimeError("reference checkpoint mismatch")
    return {str(p.relative_to(C.ROOT)): C.sha(p) for p in sorted(set(paths))}


def verify():
    path = HERE / "FREEZE.json"
    saved = json.loads(path.read_text())
    if payload() != saved:
        raise RuntimeError("freeze mismatch: stop and make a new version")
    return C.sha(path)


def freeze():
    if (HERE / "FREEZE.json").exists():
        return verify()
    if OUTPUT.exists():
        raise RuntimeError("cannot create first freeze after outputs exist")
    C.write(HERE / "FREEZE.json", payload())
    return verify()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(verify() if args.verify else freeze())
