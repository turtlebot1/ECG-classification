import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.impute import SimpleImputer
import torch.nn as nn
import torch.nn.functional as F
import torch
import math
import json

# accuracy imporvemet
from imblearn.over_sampling import ADASYN

# Different networks experimented with
class Simple_CNN(nn.Module):
  def __init__(self, num_features):
    super().__init__()
    self.conv1 = nn.Conv1d(1,32,kernel_size=3,padding=1) # exp with 16,32,64,128 and multiple fc and conv

    self.conv2 = nn.Conv1d(32,64,kernel_size=3,padding=1)
    self.pool = nn.MaxPool1d(2)
    self.fc1 = nn.Linear((num_features//2)*64, 128)
    # self.dropout1 = nn.Dropout(0.25)
    self.fc2 = nn.Linear(128,5)

  def forward(self, x):
    x = torch.relu(self.conv1(x))
    x = self.pool(torch.relu(self.conv2(x)))
    x = x.view(x.size(0),-1)
    x = torch.relu(self.fc1(x))
    # x = self.dropout1(x)
    x = self.fc2(x)
    return x

class DenseBlock1D(nn.Module):
  def __init__(self, in_channels, growth_rate): # gr experimented with 4, 8, 16, 32
    super().__init__()
    self.bn = nn.BatchNorm1d(in_channels)
    self.relu = nn.ReLU(inplace=True)
    self.conv = nn.Conv1d(in_channels, growth_rate, kernel_size=3, padding=1)

  def forward(self, x):
    out = self.conv(self.relu(self.bn(x)))
    out = torch.cat([x, out], dim=1)
    return out

class DenseNet1D(nn.Module):
  def __init__(self, num_features):
    super().__init__()
    self.num_classes=5
    self.growth_rate=4                 #gr - exp with 4, 8,16,32
    self.num_blocks=1
    self.conv1 = nn.Conv1d(1, self.growth_rate*2, kernel_size=3, padding=3)
    
    self.blocks = nn.ModuleList()
    input_length = self.growth_rate*2
    for _ in range(self.num_blocks):
      block = DenseBlock1D(input_length, self.growth_rate)
      self.blocks.append(block)
    #   print(input_length)
      input_length += self.growth_rate
    
    # print(self.blocks)
    self.bn = nn.BatchNorm1d(input_length)
    self.relu = nn.ReLU(inplace=True)
    self.pool = nn.AdaptiveAvgPool1d(1)
    self.fc = nn.Linear(input_length, self.num_classes)
  
  def forward(self, x):
    x = self.conv1(x)
    for block in self.blocks:
        x = block(x)
    x = self.relu(self.bn(x))
    x = self.pool(x).squeeze(-1)
    x = self.fc(x)
    return x

class Dense_ConvNet1D(nn.Module):
  def __init__(self, num_features, num_classes=5):
    super().__init__()
    self.conv1 = nn.Conv1d(1, 64, kernel_size=7, padding=3)
    self.bn1 = nn.BatchNorm1d(64)
    self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
    self.bn2 = nn.BatchNorm1d(128)
    self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
    self.bn3 = nn.BatchNorm1d(256)
    self.pool = nn.MaxPool1d(kernel_size=2)
    # self.dropout = nn.Dropout(0.3)
    self.pooled_length = num_features // 2  
    self.fc1 = nn.Linear(256 * self.pooled_length, 128)
    self.fc2 = nn.Linear(128, num_classes)

  def forward(self, x):
    x = F.relu(self.bn1(self.conv1(x))) 
    x = F.relu(self.bn2(self.conv2(x))) 
    x = self.pool(F.relu(self.bn3(self.conv3(x)))) 
    # x = self.dropout(x)
    x = x.view(x.size(0), -1)  
    x = F.relu(self.fc1(x))
    x = self.dropout(x)
    x = self.fc2(x)
    return x

# Ecaluation Script
# Model stats evaluation
def estimate_flops(model, input_shape):
    """
    Estimate FLOPs for Linear and Conv2d layers only.
    Args:
        model (nn.Module): PyTorch model
        input_shape (tuple): shape of one input sample, e.g., (1, 3, 224, 224) or (1, input_dim)
    Returns:
        total_flops (int)
    """
    flops = 0

    def count_layer(layer, x_in, x_out):
        nonlocal flops
        # Conv2d FLOPs = Kx * Ky * Cin * Cout * Hout * Wout
        if isinstance(layer, nn.Conv1d):
            # Lout = x_out.shape[1]
            # kernel_ops = layer.kernel_size[0]
            batch_size, out_channels, out_len = x_out.shape
            in_channels = layer.in_channels
            kernel_size = layer.kernel_size[0]
            flops_layer = kernel_size * in_channels * out_channels * out_len # total floating point operations would be the product of all
            flops += flops_layer

        # Linear FLOPs = input_features * output_features
        elif isinstance(layer, nn.Linear):
            flops += layer.in_features * layer.out_features

    hooks = []
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            hooks.append(layer.register_forward_hook(count_layer))

    device = next(model.parameters()).device  # auto-detect model's device
    dummy = torch.randn(1,1,input_shape[1]).to(device)
    with torch.no_grad():
        model(dummy)

    for h in hooks:
        h.remove()

    return flops

def save_model_stats(model, input_dim, save_path="model_stats.json"):
    """
    Save parameter count and estimated FLOPs to JSON (no thop needed).
    Args:
        model (nn.Module): PyTorch model
        input_dim (int or tuple): Input feature dimension or shape
        save_path (str): Output JSON path
    """
    # Create dummy input shape
    input_shape = (1, input_dim) if isinstance(input_dim, int) else (1, *input_dim)
    print(input_shape)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())

    # Estimate FLOPs
    flops = estimate_flops(model, input_shape)

    # Format into M (millions)
    stats = {
        "flops": f"{flops/1e6:.3f}M",
        "num_parameters": f"{total_params/1e6:.3f}M"}
    return stats 
# stats = save_model_stats(model, input_dim=X_train_cnn.shape[2], save_path="best_model_info.json")
# print(stats)

# load train and test data into pandas dataframe
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# # cleaning training data- deleting rows with nan values in the 'type' colmn and 'record column, 
# # followed by encoding 'record' column for getting numeric values while imputing
print(train_df['type'].value_counts())
train_df = train_df.dropna(subset='type', axis=0) 
train_df = train_df.dropna(subset='record', axis=0)
test_df = test_df.dropna(subset='record', axis=0)
# unique values of record and all the values starting with 'I' for comparison
all_records = train_df['record'].unique()
i_records = train_df[train_df['record'].str.startswith('I')]['record'].unique()

# lstrip 'I' in train
train_df['record'] = train_df['record'].str.lstrip('I')
i_records_test = test_df[test_df['record'].str.startswith('I')]['record'].unique()
# print(i_records)
# print(i_records_test)

# check to see if test has any additional elements with 'I'
missing_elements = []
for element in i_records_test:
    if element not in i_records:
        missing_elements.append(element)
# print(missing_elements)

# lstrip 'I' in test
test_df['record'] = test_df['record'].str.lstrip('I')
i_records_test = test_df[test_df['record'].str.startswith('I')]['record'].unique()
# print(i_records_test)

# choose device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# encoding label values
label_encoder = LabelEncoder()

# missing values
missing_info = train_df['type'].isnull().sum()

# imputing missing values using median strategy
imputer = SimpleImputer(strategy='median')

# label encoding for the column 'type'
train_df['type'] = label_encoder.fit_transform(train_df['type'])
print(dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

y_train = train_df['type']
train_df = pd.DataFrame(imputer.fit_transform(train_df), columns=train_df.columns)
X = train_df.drop('type', axis=1)

# Scaling data using StandardScaler (z-transform)
scaler = StandardScaler()
X_train = scaler.fit_transform(X)

# shape augmentation for matrix operations
X_train_cnn = np.expand_dims(X_train, axis=1)
y_train = np.array(y_train, dtype=np.int64)

# Function for loading numpy into tensor loaders
def make_loader(X, y=None, batch=64, sampler=None):
  X_tensor = torch.tensor(X, dtype=torch.float32)
  if y is not None:
    y_tensor = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
  else:
    dataset = TensorDataset(X_tensor)
  return DataLoader(dataset, batch_size=batch, sampler=sampler)

train_loader = make_loader(X_train_cnn, y_train)
# val_loader   = make_loader(X_val_cnn, y_val)

# classes = np.unique(y_train)
# class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
# weights = torch.tensor(class_weights, dtype = torch.float32).to(device)

# Network call with respective loss and optimizing functions
model = DenseNet1D(num_features=X_train.shape[1]).to(device)
print(model)
criterion = nn.CrossEntropyLoss()#, label_smoothing=0.05)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# main train loop
epoch_losses = []
num_epochs = 20
for epoch in range(num_epochs):
  model.train()
  running_loss=0
  for xb, yb in train_loader:
    xb, yb = xb.to(device), yb.to(device)
    optimizer.zero_grad()
    output = model(xb)
    loss = criterion(output, yb)
    loss.backward()
    optimizer.step()
    running_loss += loss.item()
  avg_loss = running_loss / len(train_loader)
  epoch_losses.append(avg_loss)

  print(f"Epoch: {epoch + 1}, loss: {avg_loss:.4f}")
# print(len(epoch_losses))

# Plot losses
plt.figure(figsize=(10,6))
plt.plot(range(1, num_epochs+1), epoch_losses, marker='o', color='b', label='Training Loss')
plt.title("title test")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.grid(True)
plt.legend()
plt.show(block=False)
plt.pause(3)
plt.close()

# checkpoint for saving torch model
checkpoint_dir = os.getcwd()
checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_weights.pth")
# save torch model
torch.save({
    'epoch': epoch +1,
    'model_state_dict': model.state_dict(),
    'optimizer_state-dict': optimizer.state_dict(),
    'loss': avg_loss,
}, checkpoint_path)

# load model and evaluate test data
best_model_check = torch.load("model_epoch_weights.pth")
model.load_state_dict(best_model_check['model_state_dict'])
model.eval()

# Scaling data using StandardScaler (z-transform)
X = test_df
scaler = StandardScaler()
X_test = scaler.fit_transform(X)
predictions, indices = [], []
for idx, row in enumerate(X_test):
  x_tensor = torch.tensor(row, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
  output = model(x_tensor)
  pred_label = torch.argmax(output, dim=1).item()
  predictions.append(pred_label)
  indices.append(idx)

# get model description by calling the evaluate model state function
print(len(predictions), len(indices))
stats = save_model_stats(model, input_dim=X_train_cnn.shape[2], save_path="best_model_info.json")
print(stats)
preds = pd.DataFrame({"id": test_df['id'],
                      "preds_res": predictions,
                      "model_info": json.dumps(stats)})
preds.to_csv("submission.csv", index=False)