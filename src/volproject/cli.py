"""Command-line entry point: ``volproject <stage>``. Thin I/O shell around the pure core."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from volproject.config import Config, load_config
from volproject.logging_utils import setup_logging, stage

StageFn = Callable[[Config, argparse.Namespace], None]
STAGES: dict[str, StageFn] = {}


def register(name: str) -> Callable[[StageFn], StageFn]:
    def deco(fn: StageFn) -> StageFn:
        STAGES[name] = fn
        return fn

    return deco


@register("check-config")
def _check_config(cfg: Config, args: argparse.Namespace) -> None:
    with stage("check-config") as log:
        log.info("config ok: %d tickers, horizon %d", len(cfg.universe.tickers), cfg.target.horizon)


@register("download")
def _download(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.data.download import download_snapshot

    with stage("download"):
        download_snapshot(cfg, new=args.new_snapshot)


@register("data")
def _data(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.data import pipeline

    with stage("data"):
        pipeline.run(cfg, force=args.force)


@register("features")
def _features(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.features import pipeline

    with stage("features"):
        pipeline.run(cfg, force=args.force)


@register("forecast")
def _forecast(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.walkforward import pipeline

    with stage("forecast"):
        pipeline.run(cfg, scope=args.scope, group=args.group, models=args.models, force=args.force)


@register("tune")
def _tune(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.walkforward import pipeline

    with stage("tune"):
        if args.group == "lstm":
            pipeline.tune_lstm(cfg)
        else:
            pipeline.tune_lgbm(cfg, scope=args.scope)


@register("freeze")
def _freeze(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.walkforward import freeze

    with stage("freeze"):
        freeze.write_frozen(cfg, force=args.force)


@register("report")
def _report(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.reporting import report

    with stage("report"):
        report.run(cfg)


@register("evaluate")
def _evaluate(cfg: Config, args: argparse.Namespace) -> None:
    from volproject.evaluation import pipeline

    with stage("evaluate"):
        pipeline.run(cfg, scope=args.scope)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="volproject")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--smoke", action="store_true", help="run on the small committed fixture")
    parser.add_argument("--force", action="store_true", help="ignore up-to-date outputs")
    parser.add_argument("--models", nargs="*", default=None, help="restrict to these model names")
    parser.add_argument("--new-snapshot", action="store_true", help="fetch a new dated raw snapshot")
    parser.add_argument("--group", choices=["benchmarks", "lgbm", "lstm"], default="benchmarks")
    parser.add_argument("--scope", choices=["dev", "oos"], default="dev")
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = load_config()
    STAGES[args.stage](cfg, args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
