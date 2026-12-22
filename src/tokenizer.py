"""Download only the pinned tokenizer for the inspection notebook."""

from pathlib import Path
import subprocess, yaml

if __name__ == "__main__":
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        p = Path("models/qwen") / name
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists():
            tmp = p.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://huggingface.co/{cfg['model_name']}/resolve/{cfg['revision']}/{name}",
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.rename(p)
