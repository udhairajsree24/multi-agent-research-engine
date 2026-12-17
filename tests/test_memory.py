from research_engine.memory import Episode, EpisodicMemory, ShortTermMemory


def test_short_term_memory_is_bounded():
    mem = ShortTermMemory(max_messages=3)
    for i in range(5):
        mem.add("user", f"msg {i}")
    assert len(mem) == 3
    assert mem.history()[0].content == "msg 2"


def test_episodic_store_recall_and_persistence(tmp_path):
    path = tmp_path / "episodes.json"
    mem = EpisodicMemory(path)
    mem.store(Episode("What is 17% of 2340?", "409.8", True, 1))
    mem.store(Episode("Explain RAG faithfulness", "...", True, 2))

    hits = mem.recall("percent of 2340 calculation")
    assert hits and "2340" in hits[0].task

    reloaded = EpisodicMemory(path)
    assert len(reloaded) == 2
    assert reloaded.recall("faithfulness")[0].task.startswith("Explain")
