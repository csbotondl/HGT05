def test_torch_device_available():
    import torch

    assert torch.zeros(1).item() == 0.0
