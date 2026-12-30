"""Command line interface: ``bindertriage audit`` and ``bindertriage rank``."""
from __future__ import annotations

import argparse
import sys

from .audit import (audit_by_group, audit_frame, audit_score, pooled_vs_per_group,
                    sign_stability, topk_precision)
from .data import SCORE_COLUMNS, TARGET_COLUMN, available_datasets, load_adaptyv
from .triage import rank_designs


def _load(path: str):
    import pandas as pd
    if path in available_datasets():
        return load_adaptyv(path)
    return pd.read_csv(path)


def _cmd_audit(args: argparse.Namespace) -> int:
    frame = _load(args.table)
    if args.outcome not in frame.columns:
        print(f"error: no outcome column {args.outcome!r} in {args.table}", file=sys.stderr)
        print(f"columns present: {list(frame.columns)}", file=sys.stderr)
        return 2

    scores = args.scores or SCORE_COLUMNS.get(
        args.table,
        [c for c in frame.columns
         if c != args.outcome and frame[c].dtype.kind in "fiu"],
    )
    tested = frame[frame[args.outcome].isin([0, 1])]
    print(f"{args.table}: {len(tested)} tested designs, "
          f"{int(tested[args.outcome].sum())} binders "
          f"({tested[args.outcome].mean():.1%} base rate)\n")

    audits = audit_frame(tested, scores, outcome_column=args.outcome,
                         n_bootstrap=args.bootstrap, seed=args.seed)
    print(f"Score audit ({args.bootstrap} bootstrap resamples, 95% CI)")
    print("-" * 78)
    for a in audits:
        mark = "  OK " if a.informative else "  -- "
        print(mark + str(a))
    print()

    if args.by_target:
        group_col = args.target_column or TARGET_COLUMN.get(args.table)
        if not group_col or group_col not in tested.columns:
            print(f"error: --by-target needs a target column; pass --target-column "
                  f"(table has: {[c for c in tested.columns if tested[c].dtype == object]})",
                  file=sys.stderr)
            return 2
        best_overall = audits[0].name if audits else None
        score = args.scores[0] if args.scores else best_overall
        per = audit_by_group(tested, score, group_col, args.outcome,
                             min_positives=args.min_positives,
                             n_bootstrap=args.bootstrap, seed=args.seed)
        pooled = next(a for a in audits if a.name == score)
        print(f"Per-target audit of {score} "
              f"(groups with at least {args.min_positives} binder(s))")
        print("-" * 78)
        for name, a in per.items():
            mark = "  OK " if a.informative else "  -- "
            print(f"{mark}{name:<22} AUC={a.auc:.3f} [{a.auc_lo:.3f}, {a.auc_hi:.3f}]  "
                  f"n={a.n:4d}  binders={a.n_positive:3d}")
        summary = pooled_vs_per_group(per, pooled)
        print(f"\n  {summary['verdict']}")
        if summary["n_worse_than_random"]:
            print(f"  {summary['n_worse_than_random']} target(s) significantly WORSE "
                  f"than random: a fixed threshold on this score does not transfer.")
        print()

    usable = [a for a in audits if a.informative]
    if not usable:
        print("No score in this table beats random ranking at 95% confidence.")
        print("Testing a shortlist chosen by any of them is not justified by this data.")
    else:
        best = usable[0]
        print(f"Best usable score: {best.name}")
        tk = topk_precision(tested[args.outcome], tested[best.name], args.budget,
                            name=best.name, n_bootstrap=args.bootstrap, seed=args.seed)
        print(f"  top {tk['k']}: precision {tk['precision']:.3f} "
              f"[{tk['precision_lo']:.3f}, {tk['precision_hi']:.3f}], "
              f"lift {tk['lift']:.2f}x over a base rate of {tk['base_rate']:.3f}")
        print(f"  expected binders in a {tk['k']}-well plate: "
              f"{tk['expected_hits']:.1f} vs {tk['expected_hits_random']:.1f} picking at random")
    return 0


def _cmd_crosscheck(args: argparse.Namespace) -> int:
    """Audit one score across two campaigns and test whether it points the same way."""
    a_frame, b_frame = _load(args.table_a), _load(args.table_b)
    audits = {}
    for label, frame in ((args.table_a, a_frame), (args.table_b, b_frame)):
        if args.score not in frame.columns:
            print(f"error: {label} has no column {args.score!r}", file=sys.stderr)
            return 2
        tested = frame[frame[args.outcome].isin([0, 1])]
        audits[label] = audit_score(tested[args.outcome], tested[args.score],
                                    name=args.score, n_bootstrap=args.bootstrap,
                                    seed=args.seed)
    print(f"Cross-campaign check for {args.score!r}\n" + "-" * 78)
    for label, a in audits.items():
        print(f"  {label}: {a}")
    result = sign_stability(audits)
    print(f"\n  verdict: {result['verdict']}")
    if result["point_estimate_sign_flip"]:
        print("  note: the point estimates fall on opposite sides of 0.5. Whether that is a")
        print("        real sign change or small-sample noise is not settled by these data;")
        print("        treat a fixed threshold on this score as unvalidated across campaigns.")
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    candidates = _load(args.table)
    reference = _load(args.reference)
    if args.score not in candidates.columns:
        print(f"error: candidates have no column {args.score!r}", file=sys.stderr)
        return 2
    tested = reference[reference[args.outcome].isin([0, 1])]

    result = rank_designs(
        candidates[args.score], budget=args.budget,
        reference_y=tested[args.outcome], reference_values=tested[args.score],
        name=args.score, require_informative=not args.force,
        n_bootstrap=args.bootstrap, seed=args.seed,
    )
    if result.refused:
        print(f"REFUSED: {result.reason}", file=sys.stderr)
        return 1

    id_col = next((c for c in ("design_id", "id", "name") if c in candidates.columns), None)
    print(f"Ranked by {args.score} (calibrated on {args.reference}: "
          f"{result.audit.n} tested, {result.audit.n_positive} binders)")
    print(f"  reference AUC {result.audit.auc:.3f} "
          f"[{result.audit.auc_lo:.3f}, {result.audit.auc_hi:.3f}]\n")
    print(f"{'rank':>5}  {'design':<34} {'score':>10} {'P(bind)':>8}")
    for rank, i in enumerate(result.ranking, start=1):
        label = str(candidates[id_col].iloc[i])[:34] if id_col else f"row {i}"
        print(f"{rank:>5}  {label:<34} {candidates[args.score].iloc[i]:>10.3f} "
              f"{result.probabilities[i]:>8.3f}")
    print(f"\n{result}")
    if result.out_of_range:
        print(f"warning: {result.out_of_range} candidate(s) score outside the reference range; "
              f"their probabilities are clamped to the nearest fitted value and are "
              f"extrapolations, not estimates.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bindertriage",
        description="Audit and triage de novo protein binder designs. "
                    "Tables may be CSV paths or a bundled dataset name "
                    f"({', '.join(available_datasets())}).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__import__('bindertriage').__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    common = dict(bootstrap=2000, seed=0)

    a = sub.add_parser("audit", help="measure what each score is worth on tested designs")
    a.add_argument("table")
    a.add_argument("--scores", nargs="*", default=None)
    a.add_argument("--outcome", default="y")
    a.add_argument("--budget", type=int, default=96, help="plate size for the top-k summary")
    a.add_argument("--by-target", action="store_true",
                   help="also audit the best score separately within each target")
    a.add_argument("--target-column", default=None,
                   help="column holding the target name (default: known per dataset)")
    a.add_argument("--min-positives", type=int, default=3,
                   help="skip targets with fewer binders than this (default 3)")
    a.add_argument("--bootstrap", type=int, default=common["bootstrap"])
    a.add_argument("--seed", type=int, default=common["seed"])
    a.set_defaults(func=_cmd_audit)

    c = sub.add_parser("crosscheck", help="test whether a score points the same way in two campaigns")
    c.add_argument("table_a"); c.add_argument("table_b")
    c.add_argument("--score", required=True)
    c.add_argument("--outcome", default="y")
    c.add_argument("--bootstrap", type=int, default=common["bootstrap"])
    c.add_argument("--seed", type=int, default=common["seed"])
    c.set_defaults(func=_cmd_crosscheck)

    r = sub.add_parser("rank", help="shortlist candidates under a testing budget")
    r.add_argument("table", help="candidates to rank")
    r.add_argument("--reference", required=True, help="campaign with known outcomes")
    r.add_argument("--score", required=True)
    r.add_argument("--budget", type=int, required=True)
    r.add_argument("--outcome", default="y")
    r.add_argument("--force", action="store_true",
                   help="rank even when the reference audit finds no signal")
    r.add_argument("--bootstrap", type=int, default=common["bootstrap"])
    r.add_argument("--seed", type=int, default=common["seed"])
    r.set_defaults(func=_cmd_rank)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
