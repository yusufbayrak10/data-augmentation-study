import pytest
import torch

from src.models import MODELS, build_model, count_params


@pytest.mark.parametrize("name", MODELS)
def test_forward_shape(name):
    model = build_model(name, num_classes=37, pretrained=False)
    model.eval()
    with torch.inference_mode():
        y = model(torch.randn(2, 3, 224, 224))
    assert y.shape == (2, 37)


def test_parameter_budgets():
    assert count_params(build_model("smallcnn")) < 3_000_000
    assert 11_000_000 < count_params(build_model("resnet18", pretrained=False)) < 12_000_000
    assert 23_000_000 < count_params(build_model("resnet50", pretrained=False)) < 27_000_000


def test_head_matches_num_classes():
    for name in MODELS:
        model = build_model(name, num_classes=5, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        model.eval()
        with torch.inference_mode():
            assert model(x).shape == (1, 5)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_model("vgg16")
