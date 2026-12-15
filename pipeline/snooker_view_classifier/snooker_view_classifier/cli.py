import argparse
from pathlib import Path

from .cluster_features import run_clustering
from .contact_sheets import create_contact_sheets, create_scene_pages
from .extract_features import run_extraction
from .model_backend import DinoBackend


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DINOv3 snooker view feature pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--manifest", required=True, type=Path)
    extract.add_argument("--output", required=True, type=Path)
    extract.add_argument("--model", required=True, type=Path)
    extract.add_argument("--batch-size", type=int, default=16)
    extract.add_argument("--device", default="cuda")

    cluster = subparsers.add_parser("cluster")
    cluster.add_argument("--features", required=True, type=Path)
    cluster.add_argument("--output", required=True, type=Path)
    cluster.add_argument("--min-cluster-size", type=int, default=10)
    cluster.add_argument("--min-samples", type=int, default=5)
    cluster.add_argument("--uncertainty-margin", type=float, default=0.03)

    sheets = subparsers.add_parser("contact-sheets")
    sheets.add_argument("--labels", required=True, type=Path)
    sheets.add_argument("--frames", required=True, type=Path)
    sheets.add_argument("--output", required=True, type=Path)
    sheets.add_argument("--columns", type=int, default=5)

    scene_pages = subparsers.add_parser("scene-pages")
    scene_pages.add_argument("--manifest", required=True, type=Path)
    scene_pages.add_argument("--output", required=True, type=Path)
    scene_pages.add_argument("--page-size", type=int, default=25)
    scene_pages.add_argument("--columns", type=int, default=5)
    args = parser.parse_args(argv)

    if args.command == "extract":
        result = run_extraction(
            args.manifest,
            args.output,
            DinoBackend(args.model, device=args.device),
            batch_size=args.batch_size,
        )
        print({key: value for key, value in result.items() if key != "data"})
        return 1 if result["failed"] else 0
    if args.command == "cluster":
        print(
            run_clustering(
                args.features,
                args.output,
                min_cluster_size=args.min_cluster_size,
                min_samples=args.min_samples,
                uncertainty_margin=args.uncertainty_margin,
            )
        )
        return 0
    if args.command == "contact-sheets":
        outputs = create_contact_sheets(args.labels, args.frames, args.output, columns=args.columns)
        print(f"contact_sheets={len(outputs)}")
        return 0
    outputs, annotation_csv = create_scene_pages(
        args.manifest,
        args.output,
        page_size=args.page_size,
        columns=args.columns,
    )
    print(f"scene_pages={len(outputs)} annotation_csv={annotation_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
