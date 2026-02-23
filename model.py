
import torch
import torch.nn as nn
import torch.nn.functional as F

class StudentModel(nn.Module):
    def __init__(self):
        super(StudentModel, self).__init__()
        self.fc1 = nn.Linear(784,400)
        self.fc2 = nn.Linear(400,10)

    def forward(self,x):
        x = x.view(-1,784)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
