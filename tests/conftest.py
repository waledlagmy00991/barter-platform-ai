import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def ner_model_per_test(request, monkeypatch):
    """Each test file gets the NER model it was written for, whatever the import order."""
    import integration.pipeline as pipeline
    name = request.node.fspath.basename
    if name.startswith("test_telegram"):
        monkeypatch.setenv("BARTER_NER_PATH", str(ROOT / "ner" / "user_model"))
    else:
        monkeypatch.delenv("BARTER_NER_PATH", raising=False)
    monkeypatch.setattr(pipeline, "_NER", None)
