import torch
import torch.nn as nn
from mytorch import MyConv2D

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def test_conv2d_output_shape():
    """
    Test 1: MyConv2D - Verify output shape is correct
    
    Input: (batch=2, channels=3, height=32, width=32)
    Conv2D: 3 -> 16 channels, kernel=3, stride=1, padding=1
    Expected output: (2, 16, 32, 32) since padding=1 preserves spatial dims
    """
    print("Test 1: Conv2D Output Shape")
    
    conv = MyConv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
    conv = conv.to(device)
    
    x = torch.randn(2, 3, 32, 32).to(device)
    output = conv(x)
    
    expected_shape = (2, 16, 32, 32)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    print(f"✓ Output shape is correct: {output.shape}")
    print()


def test_conv2d_with_stride_and_padding():
    """
    Test 2: MyConv2D - Verify stride and padding work correctly
    
    Input: (batch=1, channels=3, height=64, width=64)
    Conv2D: 3 -> 32 channels, kernel=5, stride=2, padding=2
    
    Output height = (64 + 2*2 - 5) / 2 + 1 = (64 + 4 - 5) / 2 + 1 = 63/2 + 1 = 32.5 -> 32
    Expected output: (1, 32, 32, 32)
    """
    print("Test 2: Conv2D with Stride and Padding")
    
    conv = MyConv2D(in_channels=3, out_channels=32, kernel_size=5, stride=2, padding=2)
    conv = conv.to(device)
    
    x = torch.randn(1, 3, 64, 64).to(device)
    output = conv(x)
    
    # (64 + 2*2 - 5) // 2 + 1 = 63 // 2 + 1 = 31 + 1 = 32
    expected_shape = (1, 32, 32, 32)
    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    print(f"✓ Output shape with stride=2 and padding=2 is correct: {output.shape}")
    print()


def test_conv2d_gradient_flow():
    """
    Test 3: MyConv2D - Verify gradients flow through the layer
    
    This test ensures that backpropagation works correctly and weights
    can be updated during training.
    """
    print("Test 3: Conv2D Gradient Flow")
    
    conv = MyConv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1, bias=True)
    conv = conv.to(device)
    
    x = torch.randn(2, 3, 32, 32).to(device)
    output = conv(x)
    
    # Compute loss and backward
    loss = output.sum()
    loss.backward()
    
    # Check that gradients exist for weights and bias
    assert conv.W.grad is not None, "Weights should have gradients"
    assert conv.b.grad is not None, "Bias should have gradients"
    assert not torch.all(conv.W.grad == 0), "Weight gradients should not be all zeros"
    assert not torch.all(conv.b.grad == 0), "Bias gradients should not be all zeros"
    
    print(f"✓ Weight grad shape: {conv.W.grad.shape}")
    print(f"✓ Bias grad shape: {conv.b.grad.shape}")
    print(f"✓ Gradients flow correctly through the layer")
    print()


def test_conv2d_no_bias():
    """
    Test 4: MyConv2D - Verify layer works without bias
    
    This test ensures the layer can work with bias=False
    """
    print("Test 4: Conv2D without Bias")
    
    conv = MyConv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1, bias=False)
    conv = conv.to(device)
    
    x = torch.randn(2, 3, 32, 32).to(device)
    output = conv(x)
    
    assert conv.b is None, "Bias should be None when bias=False"
    assert output.shape == (2, 16, 32, 32), "Output shape should be correct"
    
    print(f"✓ Bias is None: {conv.b is None}")
    print(f"✓ Output shape is correct: {output.shape}")
    print()


def test_conv2d_matches_pytorch():
    """
    Test 5: MyConv2D - Compare with PyTorch's Conv2D (same initialization)
    
    This test verifies that our implementation produces correct results
    by comparing with PyTorch's official implementation.
    """
    print("Test 5: MyConv2D Matches PyTorch Conv2D")
    
    torch.manual_seed(42)
    
    # Create custom conv
    torch.manual_seed(42)
    my_conv = MyConv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
    my_conv = my_conv.to(device)
    
    # Create PyTorch conv with same initialization
    torch.manual_seed(42)
    pytorch_conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
    pytorch_conv = pytorch_conv.to(device)
    
    # Copy weights and bias
    with torch.no_grad():
        pytorch_conv.weight.copy_(my_conv.W)
        pytorch_conv.bias.copy_(my_conv.b)
    
    x = torch.randn(2, 3, 32, 32).to(device)
    
    my_output = my_conv(x)
    pytorch_output = pytorch_conv(x)
    
    # Check if outputs are close (allowing small numerical differences)
    assert torch.allclose(my_output, pytorch_output, atol=1e-5), \
        f"Outputs should match PyTorch Conv2d. Max diff: {(my_output - pytorch_output).abs().max()}"
    
    print(f"✓ MyConv2D output matches PyTorch Conv2D")
    print(f"✓ Max difference: {(my_output - pytorch_output).abs().max().item():.2e}")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("Running Conv2D Tests")
    print("=" * 60)
    print()
    
    test_conv2d_output_shape()
    test_conv2d_with_stride_and_padding()
    test_conv2d_gradient_flow()
    test_conv2d_no_bias()
    test_conv2d_matches_pytorch()
    
    print("=" * 60)
    print("All Conv2D tests passed! ✓")
    print("=" * 60)
