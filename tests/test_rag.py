from travel_planner_agent.rag import chunk_with_overlap

def test_overlap_chunking():
    text = ("para1 " * 300) + "\n\n" + ("para2 " * 300)
    chunks = chunk_with_overlap(text, max_chars=400, overlap_chars=80)
    assert len(chunks) >= 2
    assert chunks[1][:20] != ""  # has tail context
