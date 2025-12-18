# import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import FashionMNIST

# Set the seed for reproducibility
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(0)  # Set the seed here

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Same normalization as training
])

fmnist_train = FashionMNIST("./data", train=True, transform=train_transform, download=True)
# fmnist_train, fmnist_val = torch.utils.data.random_split(fmnist_train, [50000, 10000])
train_loader = DataLoader(fmnist_train, batch_size=64, shuffle=True)
# val_loader = DataLoader(fmnist_val, batch_size=64, shuffle=False)

fmnist_test = FashionMNIST("./data", train=False, transform=test_transform, download=True)
test_loader = DataLoader(fmnist_test, batch_size=64, shuffle=False)

class FashionMNISTCNN(nn.Module):
    def __init__(self):
        super(FashionMNISTCNN, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # Add Batch Normalization layers after each convolution
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.batch_norm2 = nn.BatchNorm2d(32)
        self.batch_norm3 = nn.BatchNorm2d(64)
        self.batch_norm4 = nn.BatchNorm2d(128)

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 7 * 7, 512)  # Increase the number of neurons in fully connected layers
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 10)  # 10 classes in FashionMNIST

        # Pooling and Dropout
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        # Convolution + BatchNorm + ReLU + Pooling
        x = F.relu(self.batch_norm1(self.conv1(x)))
        x = F.relu(self.batch_norm2(self.conv2(x)))
        x = self.pool(F.relu(self.batch_norm3(self.conv3(x))))
        x = self.pool(F.relu(self.batch_norm4(self.conv4(x))))

        # Flatten the image
        x = x.view(-1, 128 * 7 * 7)

        # Fully connected layers with ReLU and Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)  # Output layer
        return x

class Trainer():
    def __init__(self, train_loader, net, optimizer, criterion):
        self.train_loader = train_loader
        # self.val_loader = val_loader
        self.net = net
        self.optimizer = optimizer
        self.criterion = criterion
        # self.best_acc = 0.0
        # self.checkpoint_path = './checkpoints/best_model.pth'

    def train(self, epoch = 1, log_freq = 200):
        self.net.train()

        for e in range(epoch):
            running_loss = 0.0
            for i, (inputs, labels) in enumerate(self.train_loader):
                inputs, labels = inputs.to(device), labels.to(device)
                self.optimizer.zero_grad()

                outputs = self.net(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()

                if (i+1) % log_freq == 0:
                    print('[%d, %5d] loss: %.3f' % (e+1, i+1, running_loss/log_freq))
                    running_loss = 0.0

            # val_loss, val_acc = self.validate()
            # print(f'Epoch[{e+1}/{epoch}], Val_Acc: {val_acc:.2f}')

            # # Checkpointing: Save model if the validation accuracy improves
            # if val_acc > self.best_acc:
            #     print(f'Validation accuracy improved from {self.best_acc:.2f}% to {val_acc:.2f}%. Saving model...')
            #     self.best_acc = val_acc
            #     self.save_checkpoint()

    # def validate(self):
    #     self.net.eval()
    #
    #     val_loss = 0.0
    #     correct = 0
    #     total = 0
    #     with torch.no_grad():
    #         for i, (inputs, labels) in enumerate(self.val_loader):
    #             inputs, labels = inputs.to(device), labels.to(device)
    #             outputs = self.net(inputs)
    #             loss = self.criterion(outputs, labels)
    #             val_loss += loss.item()
    #             _, predicted = torch.max(outputs.data, 1)
    #             total += labels.size(0)
    #             correct += (predicted == labels).sum().item()
    #
    #     val_loss /= len(self.val_loader)
    #     acc = 100 * correct / total
    #     return val_loss, acc

    # def save_checkpoint(self):
    #     """Save the model's current state as a checkpoint."""
    #     checkpoint_dir = os.path.dirname(self.checkpoint_path)
    #     if not os.path.exists(checkpoint_dir):
    #         os.makedirs(checkpoint_dir)
    #
    #     torch.save({
    #         'model_state_dict': self.net.state_dict(),
    #         'optimizer_state_dict': self.optimizer.state_dict(),
    #         'best_acc': self.best_acc
    #     }, self.checkpoint_path)
    #
    # def load_checkpoint(self):
    #     """Load the model state from a checkpoint."""
    #     checkpoint = torch.load(self.checkpoint_path)
    #     self.net.load_state_dict(checkpoint['model_state_dict'])
    #     self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     self.best_acc = checkpoint['best_acc']
    #     print(f'Model loaded. Best validation accuracy: {self.best_acc:.2f}%')


class Tester():
    def __init__(self, test_loader, net, criterion):
        self.test_loader = test_loader
        self.net = net
        self.criterion = criterion
        # self.checkpoint_path = checkpoint_path

    # def load_checkpoint(self):
    #     """Load the model state from a checkpoint."""
    #     checkpoint = torch.load(self.checkpoint_path)
    #     self.net.load_state_dict(checkpoint['model_state_dict'])
    #     print(f'Model loaded from checkpoint: {self.checkpoint_path}')

    def get_logits(self):
        """Run the model on the test set and return logits."""
        self.net.eval()  # Set the model to evaluation mode
        logits_list = []  # To store logits for all batches

        with torch.no_grad():  # Disable gradient calculations during inference
            for inputs, _ in self.test_loader:
                inputs = inputs.to(device)
                outputs = self.net(inputs)  # Get the raw logits (before softmax)
                logits_list.append(outputs.cpu().numpy())  # Move to CPU and convert to NumPy array

        logits_array = np.vstack(logits_list)  # Stack logits from all batches into a single NumPy array
        return logits_array

    def save_logits(self, logits, studentID):
        """Save the logits as a NumPy array with the specified file name."""
        filename = f'{studentID}.npy'  # Example: '123456.npy'
        np.save(filename, logits)
        print(f'Logits saved to {filename}')


fmnist_net = FashionMNISTCNN()
fmnist_net.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(fmnist_net.parameters(), lr=0.001)

trainer = Trainer(train_loader, fmnist_net, optimizer, criterion)
trainer.train(epoch=30)

tester = Tester(test_loader, fmnist_net, criterion)

# # Load the best model
# tester.load_checkpoint()

# Get logits for the test set
logits = tester.get_logits()

studentID = '20243841'
tester.save_logits(logits, studentID)







