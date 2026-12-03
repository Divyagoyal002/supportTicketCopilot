from pathlib import Path

from app.retrieval import load_markdown_chunks


def test_short_kb_articles_stay_one_chunk_each() -> None:
    chunks = load_markdown_chunks(Path("kb"))

    assert len(chunks) == 15
    assert len({chunk.article_id for chunk in chunks}) == 15
    assert all(sum(item.article_id == chunk.article_id for item in chunks) == 1 for chunk in chunks)


def test_heading_aware_splitter_splits_a_long_fixture(tmp_path: Path) -> None:
    body = " ".join(f"detail{index}" for index in range(520))
    (tmp_path / "long-guide.md").write_text(
        f"# Billing\n\n## Invoice downloads\n\n{body}\n", encoding="utf-8"
    )

    chunks = load_markdown_chunks(tmp_path)

    assert len(chunks) == 2
    assert all(chunk.article_id == "long-guide" for chunk in chunks)
    assert all(chunk.heading == "Billing > Invoice downloads" for chunk in chunks)
    assert all("long guide. Billing > Invoice downloads." in chunk.text for chunk in chunks)
