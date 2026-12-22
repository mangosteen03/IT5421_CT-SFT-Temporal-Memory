import subprocess, json, hashlib, datetime
from pathlib import Path

sources = [
    (
        "tonytan48/TempReason",
        "1646dea364ac667dd6098646da7d6638de00cc71",
        "cc-by-sa-3.0",
        "train/validation/test",
        ["val_l2.json", "train_l2.json", "test_l2.json"],
    ),
    (
        "Zhou11Alex/ValidMem",
        "786d5cd9f18e65bff6172d81fcb7c9009350a400",
        "cc-by-4.0",
        "external_test",
        ["data/cases.jsonl", "data/memories.jsonl"],
    ),
]


def download():
    info = Path("data/dataset_info.json")
    records = json.loads(info.read_text()) if info.exists() else {}
    for name, rev, license, role, files in sources[::-1]:
        url = "https://huggingface.co/datasets/" + name
        table = records.setdefault(
            name,
            dict(
                source=url,
                revision=rev,
                version="v1.1" if "Valid" in name else "L2",
                license=license,
                role=role,
                official_splits=["train"] if "Valid" in name else role.split("/"),
                files={},
            ),
        )
        for f in ["README.md"] + files:
            p = Path("data/raw") / name.split("/")[-1].lower() / Path(f).name
            if not p.exists():
                tmp = p.with_suffix(".part")
                subprocess.run(
                    [
                        "curl",
                        "--retry",
                        "3",
                        "-fsSL",
                        url + "/resolve/" + rev + "/" + f,
                        "-o",
                        str(tmp),
                    ],
                    check=True,
                )
                tmp.rename(p)
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            old = table["files"].get(f, {})
            if old and old["sha256"] != digest:
                raise ValueError(p)
            count = (
                sum(1 for line in p.open()) if f.endswith(("jsonl", "json")) else None
            )
            table["files"][f] = dict(
                path=str(p),
                sha256=digest,
                records=count,
                downloaded=datetime.datetime.fromtimestamp(
                    p.stat().st_mtime, datetime.timezone.utc
                ).isoformat(),
                status="downloaded",
                validation="hash recorded",
            )
            info.write_text(json.dumps(records, indent=2))
            print(p, count, flush=True)


if __name__ == "__main__":
    download()
