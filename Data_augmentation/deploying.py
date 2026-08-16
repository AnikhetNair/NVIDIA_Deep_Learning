import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
import torchvision.io as tv_io
import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt
from utils import MyConvBlock

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.is_available()

model = torch.load('model.pth', map_location=device)
next(model.parameters()).device