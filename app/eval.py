"""Run labeled ticket evaluation and update eval_results.md."""

from __future__ import annotations

import asyncio

from app.evaluation import ROOT, run_evaluation


async def main() -> None:
    report = await run_evaluation()
    path = ROOT / "eval_results.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {path.name}")


if __name__ == "__main__":
    asyncio.run(main())
