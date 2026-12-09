from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .artifacts import RunStore, list_runs, run_path, utc_now, write_json
from .benchmark_eval import evaluate_benchmarks, load_protocol, real_targets, verify_checkpoint_config
from .configuration import resolve_config
from .config import load_config, run_audit
from .data import file_manifest
from .legacy import default_data_path, default_manifest_path, load_legacy_checkpoint
from .models import build_model, prepare_model, unwrap_model
from .paths import REPO_ROOT, configure_environment
from .train import benchmark, run_smoke, set_seed, train_model


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=["p0", "p1_clean"], required=True)
    parser.add_argument("--protocol", default="stable_400k")
    parser.add_argument("--runtime", choices=["single_gpu", "dual_gpu"], default="single_gpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-samples", type=int)


def _diagnostics(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--diagnostic-detailed", action="store_true")
    parser.add_argument("--diagnostic-detail-interval", type=int, default=100)
    parser.add_argument("--diagnostic-snapshot-interval", type=int, default=0)
    parser.add_argument("--diagnostic-max-events", type=int, default=12)
    parser.add_argument("--diagnostic-start-epoch", type=int, default=0)
    parser.add_argument("--diagnostic-loss-threshold", type=float, default=10.0)
    parser.add_argument("--diagnostic-grad-threshold", type=float, default=1000.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="timercd-lab", description="P0/P1-clean experiment framework")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor")
    validate = sub.add_parser("validate")
    _common(validate)
    for name in ("smoke", "bench", "train"):
        command = sub.add_parser(name)
        _common(command)
        command.add_argument("--run-id", required=True)
        if name == "bench":
            command.add_argument("--batches", type=int, default=30)
        if name == "train":
            _diagnostics(command)
            command.add_argument("--resume-from")
            command.add_argument("--checkpoint-keep-last", type=int, default=2)

    evaluate = sub.add_parser("evaluate")
    source = evaluate.add_mutually_exclusive_group(required=True)
    source.add_argument("--run")
    source.add_argument("--legacy-checkpoint")
    evaluate.add_argument("--method", choices=["p0", "p1_clean"])
    evaluate.add_argument("--runtime", choices=["single_gpu", "dual_gpu"], default="single_gpu")
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--protocol", default="official_real700")
    evaluate.add_argument("--metric-workers", type=int)
    evaluate.add_argument("--run-id", required=True)

    runs = sub.add_parser("runs")
    runs.add_argument("action", choices=["list", "inspect"])
    runs.add_argument("run_id", nargs="?")
    return parser.parse_args()


def _config(args: argparse.Namespace, diagnostics: bool = False):
    diagnostic_config = None
    if diagnostics:
        if args.diagnostic_snapshot_interval and not args.diagnostic_detailed:
            raise ValueError("--diagnostic-snapshot-interval requires --diagnostic-detailed")
        diagnostic_config = {
            "enabled": True,
            "every_batch": True,
            "detailed": args.diagnostic_detailed,
            "detail_interval": args.diagnostic_detail_interval,
            "snapshot_interval": args.diagnostic_snapshot_interval,
            "max_events": args.diagnostic_max_events,
            "start_epoch": args.diagnostic_start_epoch,
            "loss_threshold": args.diagnostic_loss_threshold,
            "grad_threshold": args.diagnostic_grad_threshold,
            "reference_epoch0": None,
            "stop_on_mismatch": False,
        }
    return resolve_config(
        args.method,
        args.protocol,
        args.runtime,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_samples=args.max_samples,
        diagnostics=diagnostic_config,
    )


def _model(config):
    set_seed(config.seed)
    return prepare_model(build_model(config.raw), config.raw)


def _doctor() -> dict:
    data_path = default_data_path()
    manifest_path = default_manifest_path()
    if not data_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing 400k data or manifest: {data_path}, {manifest_path}")
    manifest = file_manifest(data_path, manifest_path)
    return {
        "status": "passed",
        "repo_root": str(REPO_ROOT),
        "data_path": str(data_path),
        "data_bytes": data_path.stat().st_size,
        "declared_data_sha256": manifest["declared"]["pickle_sha256"],
        "cuda_available": torch.cuda.is_available(),
        "visible_gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
    }


def _execute(args: argparse.Namespace) -> None:
    if args.command == "doctor":
        print(json.dumps(_doctor(), ensure_ascii=False, indent=2))
        return
    if args.command == "runs":
        if args.action == "list":
            print(json.dumps(list_runs(), ensure_ascii=False, indent=2))
        else:
            if not args.run_id:
                raise ValueError("runs inspect requires a run_id")
            print(json.dumps(json.loads((run_path(args.run_id) / "status.json").read_text(encoding="utf-8")), indent=2))
        return
    if args.command == "validate":
        config = _config(args)
        print(json.dumps({"status": "valid", "experiment_id": config.experiment_id}, indent=2))
        return
    if args.command == "evaluate":
        _evaluate(args)
        return

    config = _config(args, diagnostics=args.command == "train" and args.diagnostics)
    if args.command == "train" and args.resume_from and not Path(args.resume_from).is_file():
        raise FileNotFoundError(args.resume_from)
    if args.command == "train" and args.checkpoint_keep_last < 2:
        raise ValueError("--checkpoint-keep-last must be at least 2")
    store = RunStore(args.run_id)
    status = store.create(config, sys.argv, args.command)
    try:
        audit = run_audit(config)
        write_json(store.path / "data_manifest.json", audit["data_manifest"])
        write_json(store.path / "audit.json", audit)
        model = _model(config)
        if args.command == "smoke":
            write_json(store.path / "smoke.json", run_smoke(model, config.raw))
        elif args.command == "bench":
            benchmark(model, config.raw, store.path, args.batches)
        else:
            write_json(store.path / "smoke.json", run_smoke(model, config.raw))
            result = train_model(
                model,
                config.raw,
                store.path,
                resume_from=Path(args.resume_from) if args.resume_from else None,
                checkpoint_keep_last=args.checkpoint_keep_last,
            )
            write_json(store.path / "metrics" / "train.json", result)
        status["status"] = "completed"
        status["completed_utc"] = utc_now()
        store.set_status(status)
    except BaseException as exc:
        status["status"] = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
        status["error"] = repr(exc)
        status["completed_utc"] = utc_now()
        store.set_status(status)
        raise


def _evaluate(args: argparse.Namespace) -> None:
    protocol_path = REPO_ROOT / "experiments" / "configs" / "evaluation" / f"{args.protocol}.json"
    protocol = load_protocol(protocol_path)
    if args.metric_workers is not None:
        if args.metric_workers <= 0:
            raise ValueError("--metric-workers must be a positive integer")
        protocol["metric_workers"] = args.metric_workers
    real_targets(protocol["real_data_dir"])
    if args.run:
        source_dir = run_path(args.run)
        config = load_config(source_dir / "config.json")
        checkpoint = Path(args.checkpoint) if args.checkpoint else source_dir / "checkpoints" / "best.pth"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        verify_checkpoint_config(payload, config.raw)
        epoch = int(payload.get("epoch", -1))
        state_dict = payload["model_state_dict"]
        model = _model(config)
        unwrap_model(model).load_state_dict(state_dict, strict=True)
        del payload, state_dict
    else:
        if not args.method:
            raise ValueError("--method is required with --legacy-checkpoint")
        runtime = {"parallel": "data_parallel", "gpu_ids": [0, 1]} if args.runtime == "dual_gpu" else {
            "parallel": "none", "gpu_ids": None
        }
        config, model, epoch = load_legacy_checkpoint(args.legacy_checkpoint, args.method, runtime)
        checkpoint = Path(args.legacy_checkpoint)
    store = RunStore(args.run_id)
    status = store.create(config, sys.argv, "evaluate")
    try:
        write_json(store.path / "eval_config.json", protocol)
        set_seed(protocol["seed"])
        torch.set_num_threads(protocol["cpu_threads"])
        evaluate_benchmarks(
            model,
            config.raw,
            store.path,
            checkpoint,
            protocol,
            checkpoint_epoch=epoch,
            real_only=protocol["eval_real_only"],
        )
        status["status"] = "completed"
        status["completed_utc"] = utc_now()
        store.set_status(status)
    except BaseException as exc:
        status["status"] = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
        status["error"] = repr(exc)
        status["completed_utc"] = utc_now()
        store.set_status(status)
        raise


def main() -> None:
    configure_environment()
    args = parse_args()
    _execute(args)


if __name__ == "__main__":
    main()
