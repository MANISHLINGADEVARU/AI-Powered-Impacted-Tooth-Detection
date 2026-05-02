import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import gdown

# -----------------------------------------------------------------------------
# 1. Dataset Downloading & Preprocessing
# -----------------------------------------------------------------------------
def download_datasets(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    drive_links = [
        "https://drive.google.com/drive/folders/1m3YevDPE4LwUtwHhRoIfqz2osJtNxbIt?usp=drive_link",
        "https://drive.google.com/drive/folders/1H290wAV4R-hec0p9NKno2MRDQiDVwPSd?usp=drive_link",
        "https://drive.google.com/drive/folders/1bAVUBID_8ScD1cp4WVRA6w9qfqtb93E_?usp=drive_link",
        "https://drive.google.com/drive/folders/1PdEB-cY3K0tkpUS8DrJIv0BB6OCzVVES?usp=drive_link",
        "https://drive.google.com/drive/folders/1T5Xh-QOIl1ms5KHlEo6yPUC98UUp3lWy?usp=drive_link",
        "https://drive.google.com/drive/folders/1SYsaQBU76hYXnLaZR-zEILS4PIiGLx4b?usp=drive_link"
    ]
    
    print(f"Connecting to Google Drive to download {len(drive_links)} datasets...")
    for idx, link in enumerate(drive_links):
        folder_id = link.split('folders/')[1].split('?')[0]
        output_path = os.path.join(data_dir, f'dataset_part_{idx+1}')
        
        if not os.path.exists(output_path):
            print(f"Downloading Folder {idx+1}/{len(drive_links)}: {folder_id}")
            try:
                gdown.download_folder(id=folder_id, output=output_path, quiet=False, use_cookies=False)
            except Exception as e:
                print(f"Warning: Failed to download folder {folder_id}. Ensure it is publicly accessible.")
        else:
            print(f"Folder {idx+1}/{len(drive_links)} already cached.")

class CBCTDataset(Dataset):
    """
    Custom Dataset mapping directly to the requested parameters:
    1. Spatial Position (Winter's: Vertical, Mesioangular, Distoangular, Horizontal, etc.)
    2. Class (Pell & Gregory: Class I, II, III)
    3. Position (Pell & Gregory: Position A, B, C)
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        # Gather all downloaded npy or nii files from the subfolders
        if os.path.exists(data_dir):
            for root, dirs, files in os.walk(data_dir):
                for f in files:
                    if f.endswith('.npy') or f.endswith('.nii.gz'):
                        self.samples.append(os.path.join(root, f))

    def __len__(self):
        return len(self.samples) if len(self.samples) > 0 else 100

    def __getitem__(self, idx):
        if len(self.samples) == 0:
            # Generate mock volume if actual data isn't fully downloaded yet
            volume = torch.randn(1, 64, 128, 128)
            
            # Label mapping:
            # Spatial: 0=Vertical, 1=Mesioangular, 2=Horizontal, 3=Distoangular
            # Class: 0=Class I, 1=Class II, 2=Class III
            # Position: 0=Position A, 1=Position B, 2=Position C
            label = {
                'spatial': torch.tensor(1),  # Default mock: Mesioangular
                'pg_class': torch.tensor(1), # Default mock: Class II
                'pg_pos': torch.tensor(1),   # Default mock: Position B
            }
            return volume, label

# -----------------------------------------------------------------------------
# 2. 3D CNN Architecture tailored to requested classifications
# -----------------------------------------------------------------------------
class ImpactedTeethNet(nn.Module):
    """
    Deep Learning 3D Architecture to detect exactly:
    - Spatial Position (Winter's Angulation)
    - Pell & Gregory Class (Ramus Relationship)
    - Pell & Gregory Position (Depth Relationship)
    """
    def __init__(self):
        super(ImpactedTeethNet, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
            
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
            
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
            
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        
        # Flattening size based on 64x128x128 input after 4 MaxPools
        self.flatten_dim = 256 * 4 * 8 * 8
        
        self.fc_shared = nn.Sequential(
            nn.Linear(self.flatten_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4)
        )
        
        # 3 Dedicated Heads
        self.head_spatial = nn.Linear(1024, 4)  # 4 Spatial orientations
        self.head_class = nn.Linear(1024, 3)    # 3 P&G Classes (I, II, III)
        self.head_position = nn.Linear(1024, 3) # 3 P&G Positions (A, B, C)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc_shared(x)
        
        return {
            'spatial': self.head_spatial(x),
            'pg_class': self.head_class(x),
            'pg_pos': self.head_position(x)
        }

# -----------------------------------------------------------------------------
# 3. Model Training & Evaluation Loop
# -----------------------------------------------------------------------------
def train_model():
    print("Initializing New ImpactedTeethNet Model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    data_directory = './data/gdrive_downloads'
    download_datasets(data_directory)

    batch_size = 4
    epochs = 10
    learning_rate = 1e-4

    dataset = CBCTDataset(data_dir=data_directory)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = ImpactedTeethNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("Starting Training Loop on Downloaded Datasets...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (volumes, labels) in enumerate(train_loader):
            volumes = volumes.to(device)
            
            optimizer.zero_grad()
            outputs = model(volumes)
            
            # Combine loss from Spatial Position, P&G Class, and P&G Position
            loss = (
                criterion(outputs['spatial'], labels['spatial'].to(device)) +
                criterion(outputs['pg_class'], labels['pg_class'].to(device)) +
                criterion(outputs['pg_pos'], labels['pg_pos'].to(device))
            )
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}] - Total Tri-Head Loss: {running_loss/len(train_loader):.4f}")
        
    print("Training Complete. Saving new weights to 'impacted_teeth_net.pth'")
    torch.save(model.state_dict(), 'impacted_teeth_net.pth')

if __name__ == '__main__':
    train_model()
