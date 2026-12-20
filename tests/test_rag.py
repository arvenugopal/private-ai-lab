from conftest import SAMPLES

from privatelab.rag import NOT_FOUND


def test_ingest_folder_then_unchanged(lab):
    first = lab.ingest_path(SAMPLES)
    assert {r["status"] for r in first} == {"indexed"}
    assert lab.store.count() > 4
    again = lab.ingest_path(SAMPLES)
    assert {r["status"] for r in again} == {"unchanged"}


def test_changed_file_replaces_old_version(lab):
    lab.ingest_bytes("note.md", b"# Note\nThe firewall change window is Sunday.")
    lab.ingest_bytes("note.md", b"# Note\nThe firewall change window is Saturday.")
    docs = lab.store.documents()
    assert len(docs) == 1
    texts = [h.chunk.text for h in lab.store.search(lab.llm.embed(["firewall"])[0], 5)]
    assert all("Saturday" in t for t in texts)


def test_ask_cites_only_retrieved_sources(lab, fake):
    lab.ingest_path(SAMPLES)
    fake.chat_fn = lambda p: {"content": "Prompts are kept for 30 days [1]. Also see [9]."}
    ans = lab.ask("How long are prompts and model outputs kept for audit retention?")
    assert ans.grounded
    assert [c.n for c in ans.citations] == [1]  # [9] was never retrieved, so it is dropped
    assert ans.citations[0].source == "harbourline-ai-usage-policy.md"
    assert ans.citations[0].location == "Retention"
    # the prompt sent to the model carries numbered sources and the question
    body = [b for p, b in fake.calls if p == "/api/chat"][-1]
    assert "[1] (harbourline-ai-usage-policy.md, Retention)" in body["messages"][1]["content"]
    assert body["think"] is False


def test_unrelated_question_is_refused_without_a_model_call(lab, fake):
    lab.ingest_path(SAMPLES)
    ans = lab.ask("Who won the football world cup?")
    assert ans.answer == NOT_FOUND and not ans.grounded
    assert fake.chat_calls() == 0


def test_model_refusal_is_not_grounded(lab, fake):
    lab.ingest_path(SAMPLES)
    fake.chat_fn = lambda p: {"content": NOT_FOUND}
    ans = lab.ask("What is the approved capital budget tranche for Q1 2027?")
    assert not ans.grounded


def test_empty_index(lab, fake):
    assert lab.ask("anything").answer == NOT_FOUND
    assert fake.chat_calls() == 0
