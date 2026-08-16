#importing different libraries
import torch.nn as nn
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

#checking device, rn uses cpu since pytorch doesnt support 5070
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.is_available()

#creating/reading the two data stes
train_df = pd.read_csv("data/asl_data/sign_mnist_train.csv") #used for training i.e flashcards
valid_df = pd.read_csv("data/asl_data/sign_mnist_valid.csv") #used for validation i.e test


#shows the first 5 rows of the data set
#print(train_df.head())

#train_df.pop set goes into y_train i.e it removes
y_train = train_df.pop('label')#This table now contains exactly 784 columns. It is purely pixel data.
y_valid = valid_df.pop('label')#: This is now a single, isolated list containing the correct letters (represented as numbers).


#We now have 27,455 images with 784 pixels each for training...

x_train = train_df.values
x_valid = valid_df.values


#This creates a massive digital canvas.
plt.figure(figsize=(40,40))
#printing 20 images
num_images = 20
for i in range(num_images):
    row = x_train[i]
    label = y_train[i]

    image = row.reshape(28,28)#reshaping the single line of 784
    #: This tells Python to divide the canvas into 1 row and 20 columns,
    # and places the current image into the correct slot as the loop ticks forward.
    plt.subplot(1, num_images, i+1)
    #This slaps the correct answer (the label) on top of the image so you can read it,
    # and turns off the messy X/Y grid lines so the picture looks clean.
    plt.title(label, fontdict={'fontsize': 30})
    plt.axis('off')
    #show image
    plt.imshow(image, cmap='gray')

x_train= x_train/255.0
# x_train = x_train / 255 is also correct in short converting 0-255 to 0-1
#x_train = train_df.values / 255
#x_valid = valid_df.values / 255

class MyDataset(Dataset):
    """"transferring my raw data of csv to torch tensor since now the data is in the correct format"""
    def __init__(self, x_df, y_df):
        self.xs = torch.tensor(x_df).float().to(device)
        """".tensor to pass on data,.flaot to convert to flaot since weights are stred in float
            .to(device) to pass on the data to device"""
        self.ys = torch.tensor(y_df).to(device)
    """When you build your DataLoader later and tell it to use a batch_size=32, 
    the DataLoader will rapidly call this exact function 32 times. 
    It says, "Give me the image and label at index position 45," 
    and this function fetches that specific row and returns it."""
    def __getitem__(self, idx):
        x = self.xs[idx]
        y = self.ys[idx]
        return x, y

    def __len__(self):
        return len(self.xs)

BATCH_SIZE = 32

train_data = MyDataset(x_train, y_train)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
train_N = len(train_loader.dataset)

valid_data = MyDataset(x_valid, y_valid)
valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE)
valid_N = len(valid_loader.dataset)

batch = next(iter(train_loader))
print(batch)

input_size = 28 * 28
n_classes = 26

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(input_size, 512),
    nn.ReLU(),
    nn.Linear(512,512),
    nn.ReLU(),
    nn.Linear(512,512),
    nn.ReLU(),
    nn.Linear(512,n_classes),

)
#model = torch.compile(model.to(device))
loss_function = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters())


def get_batch_accuracy(output, y, N):
    # 1. Find the model's prediction (the neuron with the highest score)
    pred = output.argmax(dim=1)

    correct = pred.eq(y.view_as(pred)).sum().item()
    return correct / N

    # 3. Divide by the total number of images in the entire dataset (train_N)
    return correct / N
def train():
    loss = 0
    accuracy = 0

    model.train()
    for x, y in train_loader:
        output = model(x)
        optimizer.zero_grad()
        batch_loss = loss_function(output, y)
        batch_loss.backward()
        optimizer.step()

        loss += batch_loss.item()
        accuracy += get_batch_accuracy(output, y, train_N)
    print('Train - Loss: {:.4f} Accuracy: {:.4f}'.format(loss, accuracy))

def validate():
    loss = 0
    accuracy = 0

    model.eval()
    with torch.no_grad():
        for x, y in valid_loader:
            output = model(x)

            loss += loss_function(output, y).item()
            accuracy += get_batch_accuracy(output, y, valid_N)
    print('Valid - Loss: {:.4f} Accuracy: {:.4f}'.format(loss, accuracy))

epochs = 20

for epoch in range(epochs):
    print('Epoch: {}'.format(epoch))
    train()
    validate()


