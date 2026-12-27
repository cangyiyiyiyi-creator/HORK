"""Check the submission asset manifest against a local workspace copy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "reproducibility/audit_v1/SUBMISSION_ASSET_FILE_MANIFEST.csv"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", required=True, type=Path,
                        help="Root containing the RESEARCH/ paths in the manifest")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    workspace_root = args.workspace_root.resolve()
    errors = []
    checked = 0
    total_bytes = 0

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required_columns = {"path", "bytes", "sha256"}
        if not required_columns.issubset(rows.fieldnames or []):
            raise SystemExit("Manifest must contain path, bytes, and sha256 columns")

        for row in rows:
            relative_path = Path(row["path"])
            if relative_path.is_absolute():
                errors.append({"path": row["path"], "reason": "absolute_path"})
                continue

            path = (workspace_root / relative_path).resolve()
            if not path.is_relative_to(workspace_root):
                errors.append({"path": row["path"], "reason": "path_outside_workspace"})
                continue
            if not path.is_file():
                errors.append({"path": row["path"], "reason": "missing_file"})
                continue

            expected_bytes = int(row["bytes"])
            if path.stat().st_size != expected_bytes:
                errors.append({"path": row["path"], "reason": "size_mismatch"})
                continue

            actual_sha256 = sha256_file(path)
            if actual_sha256 != row["sha256"].lower():
                errors.append({"path": row["path"], "reason": "sha256_mismatch"})
                continue

            checked += 1
            total_bytes += expected_bytes

    print(json.dumps({"passed": not errors, "checked_files": checked,
                      "checked_bytes": total_bytes, "errors": errors},
                     ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
