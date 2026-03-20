import torch
import torch.nn as nn
from mytorch import MyMaxPool2D

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def test_maxpool2d_output_shape():
    """
    Test 1: MyMaxPool2D - Verify output shape is correct
    
    Input: (batch=2, channels=16, height=32, width=32)
    MaxPool2D: kernel=2, stride=2 (default stride = kernel_size)
    Expected output: (2, 16, 16, 16) since 32/2 = 16
    """
    print("Test 1: MaxPool2D Output Shape")
    
    pool = MyMaxPool2D(kernel_size=2)
    pool = pool.to(device)
    
    x = torch.randn(2, 16, 32, 32).to(device)
    output = pool(x)
    
    expected_shape = (2, 16, 16, 16)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    print(f"✓ Output shape is correct: {output.shape}")
    print()


def test_maxpool2d_with_custom_stride():
    """
    Test 2: MyMaxPool2D - Verify custom stride works
    
    Input: (batch=1, channels=32, height=64, width=64)
    MaxPool2D: kernel=3, stride=2
    
    Output height = (64 - 3) // 2 + 1 = 61 // 2 + 1 = 30 + 1 = 31
    Expected output: (1, 32, 31, 31)
    """
    print("Test 2: MaxPool2D with Custom Stride")
    
    pool = MyMaxPool2D(kernel_size=3, stride=2)
    pool = pool.to(device)
    
    x = torch.randn(1, 32, 64, 64).to(device)
    output = pool(x)
    
    # (64 - 3) // 2 + 1 = 31
    expected_shape = (1, 32, 31, 31)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    print(f"✓ Output shape with kernel=3, stride=2 is correct: {output.shape}")
    print()


def test_maxpool2d_max_values():
    """
    Test 3: MyMaxPool2D - Verify it actually computes max correctly
    
    Create a simple input where we can manually verify max pooling
    """
    print("Test 3: MaxPool2D Computes Correct Max Values")
    
    # Create a simple 4x4 input with known values
    x = torch.tensor([
        [[[1., 2., 3., 4.],
          [5., 6., 7., 8.],
          [9., 10., 11., 12.],
          [13., 14., 15., 16.]]]
    ]).to(device)
    
    pool = MyMaxPool2D(kernel_size=2, stride=2)
    pool = pool.to(device)
    
    output = pool(x)
    
    # Expected: max of each 2x2 block
    # [[6, 8], [14, 16]]
    expected = torch.tensor([
        [[[6., 8.],
          [14., 16.]]]
    ]).to(device)
    
    assert torch.allclose(output, expected), \
        f"Max pooling values incorrect. Expected {expected}, got {output}"
    print(f"✓ Max pooling computes correct values")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output values: {output.squeeze().tolist()}")
    print()


def test_maxpool2d_matches_pytorch():
    """
    Test 4: MyMaxPool2D - Compare with PyTorch's MaxPool2d
    
    Verify our implementation produces identical results to PyTorch
    """
    print("Test 4: MyMaxPool2D Matches PyTorch MaxPool2d")
    
    my_pool = MyMaxPool2D(kernel_size=2, stride=2)
    my_pool = my_pool.to(device)
    
    pytorch_pool = nn.MaxPool2d(kernel_size=2, stride=2)
    pytorch_pool = pytorch_pool.to(device)
    
    x = torch.randn(2, 16, 32, 32).to(device)
    
    my_output = my_pool(x)
    pytorch_output = pytorch_pool(x)
    
    assert torch.allclose(my_output, pytorch_output, atol=1e-6), \
        f"Outputs should match PyTorch MaxPool2d. Max diff: {(my_output - pytorch_output).abs().max()}"
    
    print(f"✓ MyMaxPool2D output matches PyTorch MaxPool2d")
    print(f"✓ Max difference: {(my_output - pytorch_output).abs().max().item():.2e}")
    print()


def test_maxpool2d_default_stride():
    """
    Test 5: MyMaxPool2D - Verify stride defaults to kernel_size
    
    When stride is not specified, it should equal kernel_size
    """
    print("Test 5: MaxPool2D Default Stride")
    
    pool = MyMaxPool2D(kernel_size=3)
    pool = pool.to(device)
    
    assert pool.stride == 3, f"Default stride should equal kernel_size. Got stride={pool.stride}"
    
    x = torch.randn(1, 16, 64, 64).to(device)
    output = pool(x)
    
    # With kernel=3, stride=3: (64 - 3) // 3 + 1 = 21
    expected_height = (64 - 3) // 3 + 1
    assert output.shape[2] == expected_height and output.shape[3] == expected_height, \
        f"Expected size {expected_height}, got {output.shape[2]}"
    
    print(f"✓ Default stride equals kernel_size: {pool.stride}")
    print(f"✓ Output shape is correct: {output.shape}")
    print()


def test_maxpool2d_preserves_channels():
    """
    Test 6: MyMaxPool2D - Verify it preserves number of channels
    
    Max pooling should not change the number of channels
    """
    print("Test 6: MaxPool2D Preserves Channels")
    
    pool = MyMaxPool2D(kernel_size=2, stride=2)
    pool = pool.to(device)
    
    for in_channels in [1, 16, 32, 64]:
        x = torch.randn(2, in_channels, 32, 32).to(device)
        output = pool(x)
        
        assert output.shape[1] == in_channels, \
            f"Number of channels should be preserved. Expected {in_channels}, got {output.shape[1]}"
    
    print(f"✓ Channels are preserved for all tested channel counts")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("Running MaxPool2D Tests")
    print("=" * 60)
    print()
    
    test_maxpool2d_output_shape()
    test_maxpool2d_with_custom_stride()
    test_maxpool2d_max_values()
    test_maxpool2d_matches_pytorch()
    test_maxpool2d_default_stride()
    test_maxpool2d_preserves_channels()
    
    print("=" * 60)
    print("All MaxPool2D tests passed! ✓")
    print("=" * 60)
