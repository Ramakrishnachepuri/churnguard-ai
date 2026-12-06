"""Command line entry point: ``churnguard data | train | demo | ensure-artifacts``."""

from __future__ import annotations

import argparse
import json
import sys

from churnguard.config import Paths
from churnguard.copilot import RetentionCopilot
from churnguard.generate import GeneratorConfig
from churnguard.workflow import Artifacts, build_data, train_and_score


def _cmd_data(args: argparse.Namespace) -> None:
    cfg = GeneratorConfig(seed=args.seed, n_initial=args.customers, monthly_signups=args.monthly_signups)
    report = build_data(Paths(), cfg)
    print(f"Raw tables: {json.dumps(report['raw_row_counts'])}")
    print(f"Layer rows: {json.dumps(report['layer_rows'])}")
    for c in report["checks"]:
        mark = "PASS" if c["passed"] else ("FAIL" if c["severity"] == "error" else "WARN")
        print(f"  [{mark}] {c['layer']:<8} {c['name']:<30} {c['description']}")
    print(f"Data quality: {report['passed']} passed, {report['failed']} failed")


def _cmd_train(args: argparse.Namespace) -> None:
    report = train_and_score(Paths(), seed=args.seed)
    m = report["test_metrics"]["model_calibrated"]
    b = report["test_metrics"]["baseline_logistic_regression"]
    print(f"Backend: {report['backend']}  |  test window {report['split']['test']}  |  {report['data']}")
    print(f"{'metric':<26}{'model':>10}{'baseline LR':>14}")
    for name, key in (("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Brier", "brier")):
        print(f"{name:<26}{m[key]:>10.3f}{b[key]:>14.3f}")
    print(f"{'Lift @ top decile':<26}{m['top_decile']['lift']:>10.2f}{b['top_decile']['lift']:>14.2f}")
    k = report["portfolio_at_scoring_snapshot"]
    print(
        f"Scoring snapshot {report['split']['scoring_snapshot']}: {k['active_customers']} customers, "
        f"expected MRR at risk ${k['expected_mrr_at_risk']:,.0f} ({k['expected_mrr_at_risk_pct']:.1%} of MRR)"
    )


def _cmd_demo(args: argparse.Namespace) -> None:
    paths = Paths()
    if args.rebuild or not paths.model_file.exists():
        _cmd_data(argparse.Namespace(seed=args.seed, customers=1800, monthly_signups=110))
        _cmd_train(argparse.Namespace(seed=args.seed))
    artifacts = Artifacts.load(paths)
    copilot = RetentionCopilot.from_env()
    mode = copilot.provider.name if copilot.provider else "template (no OPENAI_API_KEY set)"
    print(f"\nTop {args.top} customers by expected MRR at risk  |  copilot: {mode}\n")
    for _, row in artifacts.scores.head(args.top).iterrows():
        customer = artifacts.customer(row["customer_id"])
        pb = copilot.playbook(customer)
        print(
            f"#{customer['priority_rank']} {pb.company_name} ({customer['plan_name']}, ${pb.mrr:,.0f} MRR) "
            f"p(churn 30d)={pb.churn_probability:.1%}  at risk=${pb.revenue_at_risk_monthly:,.0f}/mo  [{pb.segment}]"
        )
        for d in customer["drivers"]:
            print(f"    - {d['description']}")
        print(f"    Play: {pb.play} -> {pb.owner} via {pb.channel}")
        print(f"    Email: {pb.email_subject}\n")


def _cmd_ensure(args: argparse.Namespace) -> None:
    paths = Paths()
    if paths.model_file.exists() and paths.scores_file.exists():
        print("Artifacts present.")
        return
    _cmd_data(argparse.Namespace(seed=42, customers=1800, monthly_signups=110))
    _cmd_train(argparse.Namespace(seed=42))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churnguard", description="ChurnGuard AI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="generate synthetic data, build the DuckDB warehouse, run DQ checks")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--customers", type=int, default=1800, help="customers at simulation start")
    p.add_argument("--monthly-signups", type=int, default=110)
    p.set_defaults(func=_cmd_data)

    p = sub.add_parser("train", help="train, calibrate, evaluate and score the latest snapshot")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("demo", help="print the top at-risk customers with drivers and playbooks")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("ensure-artifacts", help="build data and model only if missing (used by Docker)")
    p.set_defaults(func=_cmd_ensure)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
