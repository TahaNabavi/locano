"""SQLite repositories: conversations, presets, usage, model files, downloads, metrics."""

from __future__ import annotations

import time

import pytest

from local_ai_studio.data.repositories import (
    ConversationRepo,
    DownloadRepo,
    MetricsRepo,
    ModelFileRepo,
    PresetRepo,
    UsageRepo,
)
from local_ai_studio.data.types import DownloadRecord, GenerationParams
from local_ai_studio.services.models import ModelEntry, make_path_key


def test_conversation_lifecycle(db):
    repo = ConversationRepo(db)
    conv = repo.create(model="tiny", system_prompt="Be nice.", preset_id="balanced")
    assert conv.id.startswith("c_")
    assert conv.title == "New chat"
    assert repo.get(conv.id).model == "tiny"

    user = repo.add_message(conv.id, "user", "Explain gravity in one sentence, please.")
    assert user.seq == 0
    assistant = repo.add_message(conv.id, "assistant", "It pulls things together.", stats={"tps": 12.5})
    assert assistant.seq == 1

    messages = repo.messages(conv.id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].stats == {"tps": 12.5}

    refreshed = repo.get(conv.id)
    assert refreshed.message_count == 2
    assert refreshed.title == "Explain gravity in one sentence, please."

    listing = repo.list()
    assert listing[0].preview == "It pulls things together."


def test_conversation_title_is_truncated_and_only_set_once(db):
    repo = ConversationRepo(db)
    conv = repo.create()
    long_text = "word " * 40
    repo.add_message(conv.id, "user", long_text)
    title = repo.get(conv.id).title
    assert title.endswith("…")
    assert len(title) <= 48

    repo.add_message(conv.id, "user", "second question")
    assert repo.get(conv.id).title == title


def test_conversation_search_by_title_and_content(db):
    repo = ConversationRepo(db)
    first = repo.create()
    repo.add_message(first.id, "user", "Tell me about llamas")
    second = repo.create(title="Astronomy chat")

    assert [c.id for c in repo.list("llamas")] == [first.id]
    assert [c.id for c in repo.list("Astronomy")] == [second.id]
    assert [c.id for c in repo.list("no-such-term")] == []


def test_conversation_rename_update_and_params(db):
    repo = ConversationRepo(db)
    conv = repo.create(params=GenerationParams(temperature=0.1))
    repo.rename(conv.id, "  A   better   title  ")
    assert repo.get(conv.id).title == "A better title"
    repo.rename(conv.id, "   ")
    assert repo.get(conv.id).title == "New chat"

    repo.set_params(conv.id, GenerationParams(temperature=1.2, max_tokens=42), preset_id="creative")
    updated = repo.get(conv.id)
    assert updated.params.temperature == 1.2
    assert updated.params.max_tokens == 42
    assert updated.preset_id == "creative"

    conv.title = "Changed"
    conv.system_prompt = "New prompt"
    repo.update(conv)
    assert repo.get(conv.id).system_prompt == "New prompt"


def test_conversation_message_updates_and_deletion(db):
    repo = ConversationRepo(db)
    conv = repo.create()
    first = repo.add_message(conv.id, "user", "one")
    second = repo.add_message(conv.id, "assistant", "two")
    third = repo.add_message(conv.id, "user", "three")

    repo.update_message(second.id, "two edited", {"finish_reason": "stop"})
    assert repo.messages(conv.id)[1].content == "two edited"
    assert repo.messages(conv.id)[1].stats["finish_reason"] == "stop"

    repo.delete_messages_after(conv.id, first.seq)
    assert [m.content for m in repo.messages(conv.id)] == ["one"]

    repo.add_message(conv.id, "assistant", "again")
    repo.delete_messages_from_seq(conv.id, 1)
    assert [m.content for m in repo.messages(conv.id)] == ["one"]

    repo.clear_messages(conv.id)
    assert repo.messages(conv.id) == []

    repo.delete_message(third.id)  # already gone; no error
    repo.delete(conv.id)
    assert repo.get(conv.id) is None


def test_presets_builtins_and_crud(db):
    repo = PresetRepo(db)
    presets = repo.list()
    assert [p.id for p in presets] == ["balanced", "creative", "precise", "coding", "reasoning"]
    assert all(p.is_builtin for p in presets)
    assert repo.get("balanced").params.temperature == 0.7

    custom = repo.create("  My   preset ", "desc", GenerationParams(temperature=0.33))
    assert custom.name == "My preset"
    assert custom.is_builtin is False
    assert repo.get(custom.id).params.temperature == 0.33

    custom.params.temperature = 0.44
    custom.name = "Renamed"
    repo.update(custom)
    assert repo.get(custom.id).name == "Renamed"
    assert repo.get(custom.id).params.temperature == 0.44

    duplicate = repo.duplicate(custom.id)
    assert duplicate.name == "Renamed (copy)"
    assert duplicate.params.temperature == 0.44

    assert repo.delete("balanced") is False
    assert repo.delete(custom.id) is True
    assert repo.get(custom.id) is None
    assert repo.next_fallback("balanced").id != "balanced"


def test_usage_repo_counts_and_order(db):
    usage = UsageRepo(db)
    usage.touch("a", "C:\\a.gguf", "A")
    time.sleep(0.01)
    usage.touch("b", "C:\\b.gguf", "B")
    time.sleep(0.01)
    usage.touch("a", "C:\\a.gguf", "A")

    recent = usage.recent()
    assert [row["path_key"] for row in recent] == ["a", "b"]
    assert usage.all()["a"]["load_count"] == 2
    assert usage.all()["a"]["display_name"] == "A"


def _entry(path_key: str, path: str, name: str = "model.gguf") -> dict:
    return ModelEntry(
        path_key=path_key,
        path=path,
        dir="C:\\models",
        name=name,
        size=1000,
        mtime=time.time(),
        fingerprint="fp1",
        arch="llama",
        context_length=4096,
        first_seen=1.0,
        last_seen=2.0,
    ).to_db_dict()


def test_model_file_repo_upsert_missing_and_ignored(db):
    repo = ModelFileRepo(db)
    repo.upsert(_entry("k1", "C:\\models\\a.gguf"))
    repo.upsert(_entry("k2", "C:\\models\\b.gguf"))
    rows = {row["path_key"]: row for row in repo.all_rows()}
    assert set(rows) == {"k1", "k2"}
    assert rows["k1"]["arch"] == "llama"

    repo.set_missing({"k1"})
    rows = {row["path_key"]: row for row in repo.all_rows()}
    assert rows["k1"]["missing"] == 0
    assert rows["k2"]["missing"] == 1

    repo.set_ignored("k2", True)
    rows = {row["path_key"]: row for row in repo.all_rows()}
    assert rows["k2"]["ignored"] == 1
    assert rows["k2"]["missing"] == 1

    repo.set_missing(set())
    rows = {row["path_key"]: row for row in repo.all_rows()}
    assert rows["k1"]["missing"] == 1
    assert rows["k2"]["missing"] == 1  # ignored rows are not touched

    repo.set_ignored("k2", False)
    rows = {row["path_key"]: row for row in repo.all_rows()}
    assert rows["k2"]["ignored"] == 0
    assert rows["k2"]["missing"] == 0

    repo.set_missing({"k2"})
    rows = {row["path_key"]: row for row in repo.all_rows()}
    assert rows["k1"]["missing"] == 1
    assert rows["k2"]["missing"] == 0

    repo.delete("k1")
    assert {row["path_key"] for row in repo.all_rows()} == {"k2"}


def test_download_repo_and_mark_interrupted(db):
    repo = DownloadRepo(db)
    now = time.time()
    records = [
        DownloadRecord(id="d1", repo_id="o/r", filename="a.gguf", url="http://x/a", dest_path="C:\\a", status="downloading", created_at=now),
        DownloadRecord(id="d2", repo_id="o/r", filename="b.gguf", url="http://x/b", dest_path="C:\\b", status="queued", created_at=now + 1),
        DownloadRecord(id="d3", repo_id="o/r", filename="c.gguf", url="http://x/c", dest_path="C:\\c", status="completed", created_at=now + 2),
    ]
    for record in records:
        repo.save(record)

    assert [r.id for r in repo.list()] == ["d3", "d2", "d1"]
    assert repo.get("d1").status == "downloading"
    assert repo.get("d1").display_name == "a.gguf"
    assert repo.get("d1").part_path == "C:\\a.part"

    repo.mark_interrupted()
    assert repo.get("d1").status == "paused"
    assert repo.get("d2").status == "paused"
    assert repo.get("d3").status == "completed"

    repo.delete("d1")
    assert repo.get("d1") is None


def test_metrics_repo_sessions_samples_and_prune(db):
    repo = MetricsRepo(db)
    repo.start_session("s1", 100.0)
    repo.add_samples("s1", [
        {"ts": 100.0, "cpu": 10.0, "ram_used": 100, "ram_total": 200, "gpu_util": 5.0,
         "gpu_temp": 40.0, "vram_used": 50, "vram_total": 100, "server_rss": 10,
         "gen_tps": 12.0, "active_requests": 1},
        {"ts": 101.0, "cpu": 20.0, "ram_used": 110, "ram_total": 200, "gpu_util": None,
         "gpu_temp": None, "vram_used": None, "vram_total": None, "server_rss": None,
         "gen_tps": None, "active_requests": 0},
    ])
    repo.end_session("s1", 102.0)

    sessions = repo.list_sessions()
    assert sessions[0]["session_id"] == "s1"
    assert sessions[0]["samples"] == 2
    assert sessions[0]["first_ts"] == 100.0
    assert sessions[0]["last_ts"] == 101.0
    assert sessions[0]["ended_at"] == 102.0

    samples = repo.fetch_session("s1")
    assert [row["ts"] for row in samples] == [100.0, 101.0]
    assert samples[0]["cpu"] == 10.0

    repo.start_session("s2", 200.0)
    repo.add_samples("s2", [{"ts": 200.0, "cpu": 1.0}])
    repo.prune(keep=1)
    ids = [row["session_id"] for row in repo.list_sessions()]
    assert ids == ["s2"]
    assert repo.fetch_session("s1") == []


def test_metrics_add_samples_ignores_empty(db):
    repo = MetricsRepo(db)
    repo.start_session("s1", 1.0)
    repo.add_samples("s1", [])
    assert repo.list_sessions()[0]["samples"] == 0
