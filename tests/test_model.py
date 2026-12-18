import pytest

torch = pytest.importorskip("torch")
from rop.model import EMBED_DIM, RopNet  # noqa: E402

SIZE = 96  # small input: these tests check wiring, not accuracy


def _batch(n=2):
    return torch.randn(n, 3, SIZE, SIZE), torch.randn(n, 3)


@pytest.mark.parametrize("mode", ["image", "fusion"])
def test_output_shapes_both_modes(mode):
    net = RopNet(mode=mode, pretrained=False).eval()
    img, clin = _batch()
    with torch.no_grad():
        logits, emb = net(img, clin)
    assert logits.shape == (2, 4)
    assert emb.shape == (2, EMBED_DIM)


def test_image_mode_ignores_clinical():
    net = RopNet(mode="image", pretrained=False).eval()
    img, _ = _batch()
    with torch.no_grad():
        a, _ = net(img, torch.zeros(2, 3))
        b, _ = net(img, torch.full((2, 3), 99.0))
    assert torch.allclose(a, b)


def test_fusion_mode_uses_clinical():
    net = RopNet(mode="fusion", pretrained=False).eval()
    img, _ = _batch()
    with torch.no_grad():
        a, _ = net(img, torch.zeros(2, 3))
        b, _ = net(img, torch.full((2, 3), 3.0))
    assert not torch.allclose(a, b)


def test_embedding_is_image_only_in_fusion_mode():
    # Retrieval must not depend on birth details, or similar-case search would
    # differ between the two models.
    net = RopNet(mode="fusion", pretrained=False).eval()
    img, _ = _batch()
    with torch.no_grad():
        _, e1 = net(img, torch.zeros(2, 3))
        _, e2 = net(img, torch.full((2, 3), 7.0))
    assert torch.allclose(e1, e2)


def test_freeze_leaves_head_trainable():
    net = RopNet(mode="fusion", pretrained=False)
    net.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in net.features.parameters())
    assert all(p.requires_grad for p in net.head.parameters())
    assert all(p.requires_grad for p in net.embed.parameters())
    net.set_backbone_trainable(True)
    assert all(p.requires_grad for p in net.features.parameters())


def test_param_groups_split_backbone_from_new_layers():
    net = RopNet(mode="fusion", pretrained=False)
    groups = net.param_groups(1e-4, 1e-3)
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    total = sum(len(g["params"]) for g in groups)
    assert total == len(list(net.parameters())), "every parameter must be in exactly one group"


def test_bad_mode_is_rejected():
    with pytest.raises(ValueError):
        RopNet(mode="clinical_only", pretrained=False)
