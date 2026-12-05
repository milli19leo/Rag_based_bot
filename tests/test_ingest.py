from server.ingest import parse_dataset


def test_parse_dataset_preserves_commas_and_multiline_answers(tmp_path):
    dataset = tmp_path / "dataset.txt"
    dataset.write_text(
        "Q: What is CRIS?\n"
        "A: CRIS is an IT organization, under the Ministry of Railways.\n"
        "It develops railway systems.\n"
        "Category: Organization\n"
        "Q: When was it established?\n"
        "A: 1986\n",
        encoding="utf-8",
    )

    records = parse_dataset(dataset)

    assert len(records) == 2
    assert records[0]["answer"] == (
        "CRIS is an IT organization, under the Ministry of Railways.\n"
        "It develops railway systems."
    )
    assert records[0]["category"] == "Organization"
    assert records[1]["answer"] == "1986"


def test_parse_dataset_ignores_incomplete_records(tmp_path):
    dataset = tmp_path / "dataset.txt"
    dataset.write_text("Q: Missing answer\nQ: Complete?\nA: Yes\n", encoding="utf-8")

    assert parse_dataset(dataset) == [
        {"question": "Complete?", "answer": "Yes", "category": ""}
    ]
