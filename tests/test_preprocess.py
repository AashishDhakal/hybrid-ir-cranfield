from app.models import TextPreprocessor


def test_preprocess_basic():
    tp = TextPreprocessor()
    tokens = tp.preprocess("On the models of TESTING, effectiveness!!!")
    assert isinstance(tokens, list)
    assert all(isinstance(t, str) for t in tokens)
    assert "testing" in tokens
