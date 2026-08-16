import os

# MUST BE ON LINE 1: Fixes the Windows memory access violation (0xC0000005)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# Forces PyTorch to completely blind itself to the GPU to avoid driver crashes
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.optim import Adam

transform = transforms.Compose([transforms.ToTensor()])
train_set = torchvision.datasets.MNIST("./data/", train=True, download=True)
valid_set = torchvision.datasets.MNIST("./data/", train=False, download=True)

# This automatically checks for a GPU, and if it fails, falls back to the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

train_set.transform = transform
valid_set.transform = transform
batch_size = 32

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
input_size = 1 * 28 * 28
n_classes = 10
layers = [
    nn.Flatten(),
    nn.Linear(input_size, 512),  # Input
    nn.ReLU(),  # Activation for input
    nn.Linear(512, 512),  # Hidden
    nn.ReLU(),  # Activation for hidden
    nn.Linear(512, 512),  # Hidden
    nn.ReLU(),  # Activation for hidden
    nn.Linear(512, n_classes)
]

model = nn.Sequential(*layers)
model = model.to(device)  # <-- FIX: Ensure model goes to the CPU/GPU

loss_function = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters())
train_n = len(train_loader.dataset)
valid_n = len(valid_loader.dataset)


def get_batch_accuracy(output, y, N):
    pred = output.argmax(dim=1, keepdim=True)
    correct = pred.eq(y.view_as(pred)).sum().item()
    return correct / N


def train():
    loss = 0
    accuracy = 0
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        output = model(x)
        optimizer.zero_grad()
        batch_loss = loss_function(output, y)
        batch_loss.backward()
        optimizer.step()

        loss += batch_loss.item()
        accuracy += get_batch_accuracy(output, y, train_n)

    # <-- FIX: Actually return the values so the graphing loop can catch them
    return loss, accuracy


def validate():
    loss = 0
    accuracy = 0
    model.eval()
    with torch.no_grad():
        for x, y in valid_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)

            loss += loss_function(output, y).item()
            accuracy += get_batch_accuracy(output, y, valid_n)

    # <-- FIX: Actually return the values so the graphing loop can catch them
    return loss, accuracy


epochs = 5

history_train_loss = []
history_train_acc = []
history_valid_loss = []
history_valid_acc = []

for epoch in range(epochs):
    print(f'--- Epoch: {epoch} ---')

    t_loss, t_acc = train()
    v_loss, v_acc = validate()

    print(f"Train - Loss: {t_loss:.4f} | Accuracy: {t_acc:.4f}")
    print(f"Valid - Loss: {v_loss:.4f} | Accuracy: {v_acc:.4f}")

    history_train_loss.append(t_loss)
    history_train_acc.append(t_acc)
    history_valid_loss.append(v_loss)
    history_valid_acc.append(v_acc)

# DRAWING THE GRAPHS
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(history_train_loss, label='Training Loss', color='blue', marker='o')
ax1.plot(history_valid_loss, label='Validation Loss', color='orange', marker='o')
ax1.set_title('Loss over Epochs')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss Score')
ax1.legend()

ax2.plot(history_train_acc, label='Training Accuracy', color='blue', marker='o')
ax2.plot(history_valid_acc, label='Validation Accuracy', color='orange', marker='o')
ax2.set_title('Accuracy over Epochs')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (as decimal)')
ax2.legend()

plt.tight_layout()
plt.show()
x_0,y_0= train_set[0]
x_input = x_0.unsqueeze(0)
prediction = model(x_input)
image = F.to_pil_image(x_0)

plt.imshow(image, cmap='gray')

plt.show()
print(prediction)
# .argmax() finds the highest score, .item() turns it into a normal Python number
final_guess = prediction.argmax(dim=1).item()

print(f"The AI thinks this image is a: {final_guess}")
