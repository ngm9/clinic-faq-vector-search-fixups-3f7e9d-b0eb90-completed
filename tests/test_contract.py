import clinic_search as cs


def handbook_store():
    store = cs.VectorStore()
    cs.index_documents(store, cs.load_documents())
    return store


def test_module_exposes_the_helper():
    for name in ("load_documents", "index_documents", "search", "build_context",
                 "answer_query", "VectorStore", "embed"):
        assert hasattr(cs, name), name


def test_blank_question_returns_safe_result():
    store = cs.VectorStore()
    for query in ("", None, "   "):
        result = cs.answer_query(query, top_k=3, store=store)
        assert result["results"] == []
        assert result["context"] == ""
        assert result["found"] is False


def test_answer_has_expected_shape():
    store = handbook_store()
    result = cs.answer_query("When does a patient have to pay their copay?", top_k=3, store=store)
    assert {"query", "results", "context", "found"} <= set(result)
    assert isinstance(result["context"], str)
    assert isinstance(result["found"], bool)
    for item in result["results"]:
        assert {"doc_id", "section", "department", "text", "score"} <= set(item)
