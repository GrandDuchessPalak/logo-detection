from model import LogoDetector
from data import get_transforms
from inference import InferencePipeline


def test_pipeline_init():
    model = LogoDetector()
    transform = get_transforms()
    pipeline = InferencePipeline(model, transform)
    assert pipeline.device in ("cpu", "cuda")


def test_predict_invalid_url_returns_none():
    model = LogoDetector()
    transform = get_transforms()
    pipeline = InferencePipeline(model, transform, timeout=1)
    result = pipeline.predict("http://invalid.invalid/x.jpg")
    assert result is None
