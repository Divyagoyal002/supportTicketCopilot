"""Compare keyword, Azure embedding, and RRF retrieval without chat calls."""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.evaluation import run_retrieval_comparison


async def main() -> None:
    report = await run_retrieval_comparison()
    output = Path(__file__).resolve().parent.parent / "retrieval_comparison.md"
    output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {output.name}")


if __name__ == "__main__":
    asyncio.run(main())
