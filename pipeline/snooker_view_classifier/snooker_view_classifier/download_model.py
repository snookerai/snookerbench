import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


CANDIDATES = (
    "facebook/dinov3-vits16-pretrain-lvd1689m",
    "facebook/dinov3-convnext-large-pretrain-lvd1689m",
)


def download(output_root: str | Path, candidates=CANDIDATES) -> Path:
    from modelscope import snapshot_download

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    errors = {}
    for model_id in candidates:
        local_dir = output_root / model_id.replace("/", "--")
        try:
            result = Path(snapshot_download(model_id, local_dir=str(local_dir)))
            metadata = {
                "model_id": model_id,
                "local_path": str(result.resolve()),
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "source": f"https://modelscope.cn/models/{model_id}",
                "license": "DINOv3 License; review the model repository before redistribution",
            }
            (output_root / "model_metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            return result
        except Exception as exc:
            errors[model_id] = str(exc)
    raise RuntimeError(f"all ModelScope candidates failed: {errors}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download an official Facebook DINOv3 ModelScope mirror")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(download(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
