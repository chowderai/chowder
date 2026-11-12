"""One collection authority shared by Python views and native document consumers."""

import pickle

import pytest
from chowder.pdf.types import ContentBlock, DocumentEnvelope, PageResult, TokenAssignment
from chowder.pipeline import WorkUnit


def test_derived_sequences_are_snapshots_and_replaceable():
    from chowder.arrow._producer.document import _full_batches

    block = ContentBlock("text", "hello", (0, 0, 1, 1), (0, 0, 1, 1))
    source = [block]
    page = PageResult(content=source, route="FAST")
    source.clear()
    assert page.content == (block,)
    assert page.content is page.content
    with pytest.raises(AttributeError):
        page.content.append(block)
    updated = page.replace(content=(*page.content, block))
    assert updated.content == (block, block)
    assert page.content == (block,)
    envelope = DocumentEnvelope(doc_id="d", page_count=1, pages=[page])
    assert envelope.pages == (page,)
    assert envelope.replace().pages == envelope.pages
    with pytest.raises(AttributeError):
        envelope.pages.clear()
    rewritten = envelope.replace(pages=[updated])
    batch = next(_full_batches(rewritten, source="test.pdf", max_batch_rows=1))
    assert [b["content"] for b in batch.column("blocks").to_pylist()[0]] == ["hello", "hello"]


def test_derived_mapping_is_read_only_and_replace_accepts_its_view():
    source = {(0, 0): "hello"}
    assignment = TokenAssignment(source, (), 5, 5)
    source[(0, 0)] = "changed"
    assert assignment.cell_text[(0, 0)] == "hello"
    assert assignment.cell_text is assignment.cell_text
    with pytest.raises(TypeError):
        assignment.cell_text[(0, 0)] = "changed"
    assert assignment.replace().cell_text == assignment.cell_text
    restored = pickle.loads(pickle.dumps(assignment))
    assert restored == assignment
    with pytest.raises(TypeError):
        restored.cell_text[(0, 0)] = "changed"
    changed = assignment.replace(cell_text={(0, 0): "updated"})
    assert changed.cell_text[(0, 0)] == "updated"
    assert assignment.cell_text[(0, 0)] == "hello"


def test_work_unit_metadata_remains_mutable():
    unit = WorkUnit(payload="test", parent_id="source")
    unit.metadata["stage"] = "complete"
    assert unit.metadata["stage"] == "complete"
