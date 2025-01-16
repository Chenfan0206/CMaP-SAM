import torch
import pytest
from languagebind import model

def test_image_processing():
    model_instance = model.YourModel()  # 替换为实际模型类
    input_tensor = torch.randn(1, 3, 448, 448)  # 输入大小为448x448

    with pytest.raises(RuntimeError, match="The size of tensor a"):
        model_instance(input_tensor)