"""Build agent workspaces for a task.

    python -m sim_adapters.runner --task mimicgen/mg1_coffee_d1.json --mode graph \
        --graph-profile hybrid --output ~/work/my_workspaces/coffee_d1_hybrid_graph --attempts 5

With `--attempts N` the output is a base name and `_01` ... `_NN` are appended; each
attempt is an independent workspace with its own ledger. `--relock ROOT` refreshes the
isolation rules of every workspace this pipeline built under ROOT.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_adapters import isolation  # noqa: E402
from sim_adapters.spec import TaskSpecError  # noqa: E402
from sim_adapters.workspace import build_workspace  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("graph", "code"), default="graph",
                        help="graph asks for a GaP workflow; code asks for policy.py")
    parser.add_argument("--graph-profile", "--profile", dest="profile", choices=("hybrid", "privileged", "vision"),
                        default="hybrid", help="what the policy may observe (applies to both modes): hybrid = "
                                               "cameras and simulator state, privileged = simulator state, "
                                               "vision = cameras only")
    parser.add_argument("--attempts", type=int, default=0,
                        help="build N independent workspaces OUTPUT_01 ... OUTPUT_NN")
    parser.add_argument("--perception", help="vision or hybrid: a perception-error preset (see sim_adapters/perturb)")
    parser.add_argument("--briefing-seeds", type=int, default=64,
                        help="reset samples for the measured briefing; 0 disables it")
    parser.add_argument("--determinism-seeds", type=int, default=3)
    parser.add_argument("--isolate", choices=("claude", "none"), default="claude",
                        help="write Claude Code deny rules that keep the agent inside its workspace")
    parser.add_argument("--seed-graph", type=Path, metavar="DIR",
                        help="graph mode: start workflow/ as a copy of this graph (workflow.json + scripts/)")
    parser.add_argument("--seed-note", type=Path, metavar="FILE",
                        help="text for the prompt's 'Starting graph' section (what the given graph does)")
    parser.add_argument("--prompt", choices=("clean", "legacy"), default="clean",
                        help="graph mode: the prompt (default clean; legacy = the prompt the released initial "
                             "privileged code was written with)")
    parser.add_argument("--relock", type=Path, metavar="ROOT",
                        help="only refresh the isolation rules of the workspaces under ROOT")
    args = parser.parse_args()
    if args.relock:
        for workspace, count in isolation.relock(args.relock):
            print(f"relocked {workspace}: {count} rules")
        return
    if args.task is None or args.output is None:
        parser.error("--task and --output are required")
    outputs = ([args.output.parent / f"{args.output.name}_{index:02d}" for index in range(1, args.attempts + 1)]
               if args.attempts else [args.output])
    existing = [path for path in outputs if path.exists()]
    if existing:
        parser.error(f"already exists: {', '.join(map(str, existing))}")
    try:
        for output in outputs:
            build_workspace(args.task, output, mode=args.mode, profile=args.profile,
                            perception=args.perception, briefing_seeds=args.briefing_seeds,
                            determinism_seeds=args.determinism_seeds, isolate=False,
                            seed_graph=args.seed_graph,
                            seed_note=args.seed_note.read_text() if args.seed_note else "",
                            prompt_style=args.prompt)
            print(f"wrote agent workspace to {output}")
    except (TaskSpecError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    if args.isolate == "claude":
        # After every attempt exists, so each one's rules deny its siblings too.
        for output in outputs:
            print(f"isolated {output}: {isolation.write_settings(output)} rules")


if __name__ == "__main__":
    main()
