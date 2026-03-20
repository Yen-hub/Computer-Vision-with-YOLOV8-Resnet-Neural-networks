import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

# GPU Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")



class MyConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):

        """
        My custom Convolution 2D layer.

        [input]
        * in_channels  : input channel number
        * out_channels : output channel number
        * kernel_size  : kernel size
        * stride       : stride size
        * padding      : padding size
        * bias         : taking into account the bias term or not (bool)

        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

        ## Create the torch.nn.Parameter for the weights and bias (if bias=True)
        ## Be careful about the size
        # ----- TODO -----
        # Weight shape: (out_channels, in_channels, kernel_size, kernel_size)
        kernel_h = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        kernel_w = kernel_size if isinstance(kernel_size, int) else kernel_size[1]
        self.W = nn.Parameter(torch.randn(out_channels, in_channels, kernel_h, kernel_w) * 0.01)
        
        # Bias shape: (out_channels,)
        if bias:
            self.b = nn.Parameter(torch.randn(out_channels) * 0.01)
        else:
            self.b = None
        
        # Move to GPU if available
        self.to(device)
            
    
    def __call__(self, x):
        
        return self.forward(x)


    def forward(self, x):
        
        """
        [input]
        x (torch.tensor)      : (batch_size, in_channels, input_height, input_width)

        [output]
        output (torch.tensor) : (batch_size, out_channels, output_height, output_width)
        """
        
        # Move input to GPU if available
        x = x.to(device)

        # call MyFConv2D here
        # ----- TODO -----
        output = F.conv2d(x, self.W, self.b, stride=self.stride, padding=self.padding)
        return output

    
class MyMaxPool2D(nn.Module):

    def __init__(self, kernel_size, stride=None):
        
        """
        My custom MaxPooling 2D layer.
        [input]
        * kernel_size  : kernel size
        * stride       : stride size (default: None)
        """
        super().__init__()
        self.kernel_size = kernel_size

        ## Take care of the stride
        ## Hint: what should be the default stride_size if it is not given? 
        ## Think about the relationship with kernel_size
        # ----- TODO -----
        self.stride = stride if stride is not None else kernel_size
        
        # Move to GPU if available
        self.to(device)


    def __call__(self, x):
        
        return self.forward(x)
    
    def forward(self, x):
        
        """
        [input]
        x (torch.tensor)      : (batch_size, in_channels, input_height, input_width)

        [output]
        output (torch.tensor) : (batch_size, out_channels, output_height, output_width)

        [hint]
        * out_channel == in_channel
        """
        
        # Move input to GPU if available
        x = x.to(device)
        
        ## check the dimensions
        self.batch_size = x.shape[0]
        self.channel = x.shape[1]
        self.input_height = x.shape[2]
        self.input_width = x.shape[3]
        
        ## Derive the output size
        # ----- TODO -----
        kernel_size = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)
        stride = self.stride if isinstance(self.stride, tuple) else (self.stride, self.stride)
        
        self.output_height = (self.input_height - kernel_size[0]) // stride[0] + 1
        self.output_width = (self.input_width - kernel_size[1]) // stride[1] + 1
        self.output_channels = self.channel

        ## Maxpooling process
        ## Feel free to use for loop
        # ----- TODO -----
        output = F.max_pool2d(x, kernel_size=self.kernel_size, stride=self.stride)
        self.x_pool_out = output
        return output


if __name__ == "__main__":

    ## Test your implementation!
    pass
