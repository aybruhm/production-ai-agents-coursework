import argparse
import asyncio

from media_agent.core.briefs import FULL_MUST_NOT_SHOW, IDEAS, SHORT_MUST_NOT_SHOW, emma_brief
from media_agent.core.settings import (
    FALLBACK_NAMES,
    FIXTURES,
    H100_SPOT_USD_PER_HOUR,
    MODEL_NAME,
    require_env,
)
from media_agent.utils.gallery import save_gallery


async def cmd_endpoint(args) -> None:
    """
    Run the Endpoint agent (Q1) and save a gallery of its images.

    Args:
        args: Parsed command-line arguments.
    """
    from media_agent.agent import endpoint

    output, session = await endpoint.run(IDEAS[args.idea])
    print(output)
    save_gallery("endpoint", session.images)


async def cmd_job(args) -> None:
    """
    Run the Job agent (Q2, Q3) and print the images and cost of each Job.

    Args:
        args: Parsed command-line arguments.
    """
    from media_agent.agent import job

    bucket = require_env("BUCKET")
    output, session = await job.run(IDEAS[args.idea], bucket, n_prompts=args.prompts)
    print(output)
    print(f"\nImages the Jobs made: len(options) = {len(session.options)}")
    for run in session.runs:
        print(
            f"{run.name}: {run.seconds:.0f} s running ({run.load_s:.0f} s model load, "
            f"{sum(run.latency_s):.0f} s generating), {run.images} images, "
            f"${run.cost_usd:.4f} at ${H100_SPOT_USD_PER_HOUR}/h, "
            f"${run.cost_per_image_usd:.4f} per image"
        )
    save_gallery("job", session.options)


async def cmd_judge(args) -> None:
    """
    Judge each test image (Q4, Q5) and print the verdicts against the references.

    Args:
        args: Parsed command-line arguments.
    """
    from media_agent.agent.judge import CASES, build_judge, try_judge
    from media_agent.llm.models import token_factory_model

    must_not_show = SHORT_MUST_NOT_SHOW if args.short_brief else FULL_MUST_NOT_SHOW
    agent = build_judge(token_factory_model(args.model), emma_brief(must_not_show))
    print(f"Judge: {args.model}\nMust not show: {must_not_show}\n")

    rows = []
    for case, expected in CASES.items():
        for i in range(args.repeat):
            row = await try_judge(agent, case)
            rows.append(row)
            mark = "✓" if row["verdict"] == expected else "✗"
            print(f"{case:<28} run {i + 1}: {row['verdict']:<6} {mark} (reference {expected})")
            for problem in row["problems"]:
                print(f"{'':<36}- {problem}")

    passes = sum(r["verdict"] == "PASS" for r in rows)
    matches = sum(r["verdict"] == CASES[r["case"]] for r in rows)
    false_accepts = sum(r["verdict"] == "PASS" and CASES[r["case"]] == "RETRY" for r in rows)
    print(f"\nPASS: {passes}/{len(rows)}")
    print(f"Match the reference: {matches}/{len(rows)}")
    print(f"False acceptances: {false_accepts}")
    save_gallery(
        "judge",
        [(FIXTURES / r["case"], f"{r['case']}: {r['verdict']}\n{r['fix']}") for r in rows],
    )


async def cmd_judge_models(args) -> None:
    """
    Compare the three Token Factory models as judges on the test images.

    Args:
        args: Parsed command-line arguments.
    """
    from media_agent.agent.judge import CASES, build_judge, try_judge
    from media_agent.llm.models import token_factory_model

    brief = emma_brief()
    models = [MODEL_NAME, *FALLBACK_NAMES]
    score = {}
    for model in models:
        agent = build_judge(token_factory_model(model), brief)
        rows = await asyncio.gather(*[try_judge(agent, case) for case in CASES])
        right = sum(r["verdict"] == CASES[r["case"]] for r in rows)
        false_accepts = sum(r["verdict"] == "PASS" and CASES[r["case"]] == "RETRY" for r in rows)
        tokens = sum(r["tokens"] for r in rows)
        score[model] = (-false_accepts, right, -tokens)
        print(
            f"\n{model}: {right}/{len(rows)} right, "
            f"false acceptances: {false_accepts}, tokens: {tokens}"
        )
        for r in rows:
            mark = "✓" if r["verdict"] == CASES[r["case"]] else "✗"
            print(f"  {r['case']:<28} {r['verdict']:<6} {mark} (reference {CASES[r['case']]})")
    best = max(models, key=lambda m: score[m])
    print(f"\nFewest false acceptances, then most right, then fewest tokens: {best}")


async def cmd_loop(args) -> None:
    """
    Run the review-and-retry loop (Q6) and print the reviews and the clip.

    Args:
        args: Parsed command-line arguments.
    """
    from media_agent.agent.judge import build_judge
    from media_agent.agent.review_loop import Card, build_agent
    from media_agent.llm.events import ToolCallPrinter
    from media_agent.llm.models import token_factory_model

    brief = emma_brief()
    card = Card(
        max_batches=args.max_batches,
        judge=build_judge(token_factory_model(args.judge_model), brief),
    )
    agent = build_agent()
    result = await agent.run(brief, deps=card, event_stream_handler=ToolCallPrinter(agent))
    print(result.output)
    print(f"\nKeyframe batches: {len(card.batches)}")
    print(f"Reviews in card.reviews: {len(card.reviews)}")
    for name, review in card.reviews.items():
        print(f"  {name}: {review.verdict}" + (f" (fix: {review.fix})" if review.fix else ""))
    print(f"card.clips: {card.clips}")
    save_gallery(
        "loop",
        [(FIXTURES / name, f"{name}: {r.verdict}\n{r.fix}") for name, r in card.reviews.items()],
    )


async def cmd_cleanup(args) -> None:
    """
    Delete leftover agent-... Endpoints and unfinished agent-... Jobs.

    Args:
        args: Parsed command-line arguments.
    """
    from media_agent.services.nebius import (
        delete_agent_endpoints,
        delete_unfinished_jobs,
        unfinished_agent_jobs,
    )

    delete_agent_endpoints()
    delete_unfinished_jobs(unfinished_agent_jobs())
    print("Check with: nebius ai endpoint list && nebius ai job list")


def main() -> None:
    """
    Parse the command line and run the chosen command.
    """
    parser = argparse.ArgumentParser(
        prog="python -m media_agent",
        description="Homework 2: media agent with GPU tools and an image judge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("endpoint", help="Q1: Endpoint the agent starts and stops (GPU)")
    p.add_argument("--idea", choices=IDEAS, default="leo")
    p.set_defaults(func=cmd_endpoint)

    p = sub.add_parser("job", help="Q2, Q3: keyframe options in one Job (GPU)")
    p.add_argument("--idea", choices=IDEAS, default="leo")
    p.add_argument("--prompts", type=int, default=4, help="prompts the instructions ask for")
    p.set_defaults(func=cmd_job)

    p = sub.add_parser("judge", help="Q4, Q5: the judge on the test images")
    p.add_argument(
        "--short-brief", action="store_true", help=f'Must not show: "{SHORT_MUST_NOT_SHOW}"'
    )
    p.add_argument("--repeat", type=int, default=1, help="judge calls per image")
    p.add_argument("--model", default=MODEL_NAME)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("judge-models", help="compare the three models as judges")
    p.set_defaults(func=cmd_judge_models)

    p = sub.add_parser("loop", help="Q6: review-and-retry loop on the replay")
    p.add_argument("--max-batches", type=int, default=2)
    p.add_argument("--judge-model", default=MODEL_NAME)
    p.set_defaults(func=cmd_loop)

    p = sub.add_parser("cleanup", help="delete leftover agent-... Endpoints and Jobs")
    p.set_defaults(func=cmd_cleanup)

    args = parser.parse_args()
    asyncio.run(args.func(args))


if __name__ == "__main__":
    main()
