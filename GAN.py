#Torch Utils
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from torchinfo import summary

#Another utils
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# We load the Macbook GPU system if it's available
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else "cpu"
print("Available Device: ", DEVICE)

# Batch_size
batch_size = 128

class _Generator(nn.Module):
    def __init__(self, generator_net: nn.Module, z_size:int):
        super().__init__()

        #Set the generator network
        self.generator_net = generator_net

        #Set the dimension of the latent space
        self.z_dim = z_size

    def generate(self, z:torch.Tensor):
        """Function that pass the data througth the generator network"""
        return self.generator_net(z)
    
    def sample(self, batch_size:int = 8):
        """Function to sample elements using a standar normal with bath_size elements and z_dim"""
        B = torch.randn(batch_size, self.z_dim)
        return self.generate(B)
    
    def forward(self, z:torch.Tensor = None):
        """Forward Process of the data"""
        return self.sample() if z is None else self.generate(z)
    

class _Discriminator(nn.Module):
    def __init__(self, discriminator_net: nn.Module):
        super().__init__()

        #Set the discriminator network
        self.discriminator_network = discriminator_net

    def forward(self, x:torch.Tensor):
        """Just move the informaiton thougth the discriminator network"""
        return self.discriminator_network(x)

class GAN(nn.Module):
    def __init__(self, generator_net: _Generator, discriminator:_Discriminator, epsilon=1.e-5):
        super(GAN, self).__init__()

        #Set the pieces of the GAN
        self.generator_net = generator_net
        self.discriminator_net = discriminator

        #For numerical issues, we introduce a small epsilon
        self.epsilon = epsilon
    
    def forward(self, x_real, reduction = "mean", mode="discriminator"):
        """The forward pass calculate the adversial loss, more specifictly use a part for the
        generator and another for the discriminator"""
        
        #For generation first we sample from the fake data
        x_fake_gen = self.generator_net.sample(x_real.shape[0])

        #We clip the values for numerical stability
        d_fake = torch.clamp(self.discriminator_net(x_fake_gen), self.epsilon, 1-self.epsilon)

        #The loss depent on the evaluated network
        if mode == "generator":
            #The loss for the generator is log(1-D(G(z)))
            loss = torch.log(1-d_fake)
        elif mode == "discriminator":
            #We compute the outputs of the discriminator for the real data
            d_real = torch.clamp(self.discriminator_net(x_real), self.epsilon, 1-self.epsilon)
            loss = -(torch.log(d_real))+torch.log(1-d_fake)

        return loss.sum() if reduction == "sum" else loss.mean()

    def sample(self, batch_size:int = 8):
        """Sample using the generator network"""
        return self.generator_net.sample(batch_size)