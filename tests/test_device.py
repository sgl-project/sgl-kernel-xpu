import pytest
import sgl_kernel
import torch


def test_query_device_valid():
    maj, min_ = torch.ops.sgl_kernel.query_device.default(-1)
    assert isinstance(maj, int) and maj > 0
    assert isinstance(min_, int) and min_ >= 0

    cap = sgl_kernel.get_device_capability()
    assert cap == (maj, min_)
    assert isinstance(sgl_kernel.is_xe2_arch(), bool)
    assert isinstance(sgl_kernel.is_xe3_arch(), bool)


@pytest.mark.parametrize("bad_id", [-2, 255, 256])
def test_query_device_invalid_id(bad_id):
    with pytest.raises(RuntimeError, match=f"Invalid XPU device id: {bad_id}"):
        torch.ops.sgl_kernel.query_device.default(bad_id)


def test_query_device_out_of_range():
    count = torch.xpu.device_count()
    with pytest.raises(RuntimeError, match=f"Invalid XPU device id: {count}"):
        torch.ops.sgl_kernel.query_device.default(count)


if __name__ == "__main__":
    pytest.main([__file__])
