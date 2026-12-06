import argparse
from pathlib import Path

from label.labeling_status import analize_label_voxel_volumes
import inference


def analyze_labels(args: argparse.Namespace) -> None:
    analize_label_voxel_volumes(args.dataset_dir, args.output_dir)


def run_dataset_inference(args: argparse.Namespace) -> None:
    inference.dataset_inference(
        args.dataset_dir,
        args.out_dir,
        visualize=args.visualize,
        save_out_files=args.save_out_files,
        save_log=args.save_log,
        verbose=args.verbose,
        from_start_id=args.from_start_id,
        pretrained_dir=args.pretrained_dir,
        label_filename=args.label_filename,
        ml_label_filename=args.ml_label_filename,
        reference_mls_csv=args.reference_mls_csv,
    )


def run_single_inference(args: argparse.Namespace) -> None:
    inference.main(
        args.input,
        out_dir=args.out_dir,
        visualize=args.visualize,
        save_out_files=args.save_out_files,
        verbose=args.verbose,
        model_name=args.model_name,
        pretrained_dir=args.pretrained_dir,
        base_channels=args.base_channels,
        batch_size=args.batch_size,
        roi_x=args.roi_x,
        roi_y=args.roi_y,
        use_amp=args.use_amp,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chronic subdural hematoma dataset and inference tools",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    labels_parser = subparsers.add_parser(
        "analyze-labels",
        aliases=["labels"],
        help="Analyze voxel volumes in cropped labels",
    )
    labels_parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        help="Directory containing cropped patient folders",
    )
    labels_parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        help="Directory where analyzed label CSVs are written",
    )
    labels_parser.set_defaults(handler=analyze_labels)

    dataset_parser = subparsers.add_parser(
        "dataset-inference",
        aliases=["dataset"],
        help="Run inference over a dataset",
    )
    dataset_parser.add_argument("dataset_dir", nargs="?", type=Path)
    dataset_parser.add_argument("--out-dir", "-o", type=Path)
    dataset_parser.add_argument("--pretrained-dir", type=Path, default=Path("runs/train/phase8/SwinResidualUNetDeepSegmentor/mls/dice_sum/model_epoch_8_val_loss_124.9744.pt"))
    dataset_parser.add_argument("--reference-mls-csv", type=Path, default=None)
    dataset_parser.add_argument("--from-start-id", type=int, default=0)
    dataset_parser.add_argument("--label-filename", default="cropped_label.nii.gz")
    dataset_parser.add_argument("--ml-label-filename", default="cropped_midline_label.nii.gz")
    dataset_parser.add_argument("--no-visualize", dest="visualize", action="store_false")
    dataset_parser.add_argument("--save-out-files", action="store_true")
    dataset_parser.add_argument("--save-log", action="store_true")
    dataset_parser.add_argument("--quiet", dest="verbose", action="store_false")
    dataset_parser.set_defaults(visualize=True, verbose=True, save_out_files=False, save_log=False, handler=run_dataset_inference)

    single_parser = subparsers.add_parser(
        "inference",
        aliases=["single-inference"],
        help="Run inference on one NIfTI volume",
    )
    single_parser.add_argument("input", nargs="?", type=Path, help="Path to input NIfTI volume")
    single_parser.add_argument("--out-dir", "-o", type=Path, help="Directory where output files are written")
    single_parser.add_argument("--pretrained-dir", type=Path, default=Path("runs/train/phase8/SwinResidualUNetDeepSegmentor/mls/dice_sum/model_epoch_8_val_loss_124.9744.pt"))
    single_parser.add_argument("--model-name", default="SwinResidualUNetDeepSegmentor")
    single_parser.add_argument("--base-channels", type=int, default=16)
    single_parser.add_argument("--batch-size", type=int, default=32)
    single_parser.add_argument("--roi-x", type=int, default=256)
    single_parser.add_argument("--roi-y", type=int, default=256)
    single_parser.add_argument("--no-visualize", dest="visualize", action="store_false")
    single_parser.add_argument("--no-save-out-files", dest="save_out_files", action="store_false")
    single_parser.add_argument("--quiet", dest="verbose", action="store_false")
    single_parser.add_argument("--use-amp", action="store_false")
    single_parser.set_defaults(visualize=True, save_out_files=True, verbose=True, handler=run_single_inference)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
