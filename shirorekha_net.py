#==============================================================================#
#==================== DEPENDENCIES ============================================#
#==============================================================================#
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import random
import matplotlib.pyplot as plt
#==============================================================================#
#                   Device configuration                                       #
#==============================================================================#
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#==============================================================================#
#------------------------------------------------------------------------------#
#                         Dataset Preparation
#------------------------------------------------------------------------------#
class ShirorekhaDataset(Dataset):
    """
    Dataset for Shirorekha identification and removal.
    Expects:
      - img_dir:  folder of word images (grayscale or binary)
      - mask_dir: folder of pixel-labeled masks with values {0,1,2}
                  (paper uses 1=Background, 2=Character, 3=Shirorekha)
                  We remap to {0,1,2} internally for CrossEntropyLoss.
    """
    def __init__(self, img_dir, mask_dir, transform=None, mask_transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.mask_transform = mask_transform

        self.img_paths = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir)
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)
                                  if f.lower().endswith('.png')])
        assert len(self.img_paths) == len(self.mask_paths), \
            "Mismatch between images and masks"

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('L')
        mask = Image.open(self.mask_paths[idx]).convert('L')

        if self.transform:
            img = self.transform(img)
        if self.mask_transform:
            mask = self.mask_transform(mask)
        else:
            mask = np.array(mask, dtype=np.int64)
            mask = torch.from_numpy(mask).unsqueeze(0).long()  # [1,H,W]

        # Remap labels {1,2,3} -> {0,1,2} for CrossEntropyLoss
        # (0=Background, 1=Character, 2=Shirorekha)
        mask = (mask - 1).clamp(min=0)
        return img, mask
#==============================================================================#
#                    Encoder-Decoder CNN (ShirorekhaNet)                       #
#==============================================================================#
class conv_block(nn.Module):
    """Conv + BatchNorm + ReLU block as described in the paper."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1,padding_mode='reflect')
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class encoder_block(nn.Module):
    """Conv block + MaxPool. Returns skip feature and pooled output."""
    def __init__(self, in_c, out_c, dropout=0.5):
        super().__init__()
        self.conv = conv_block(in_c, out_c)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        s = self.conv(x)                            # skip connection feature #
        p = self.pool(self.dropout(s))
        return s, p

class decoder_block(nn.Module):
    """Transposed Conv + BatchNorm + ReLU, with skip connection (summation)."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = x + skip                  # skip connection
        return x

class ShirorekhaNet(nn.Module):
    """
    Encoder-Decoder CNN for pixel-level classification:
      class 0: Background
      class 1: Character
      class 2: Shirorekha
    """
    def __init__(self, num_filters=96, num_classes=3):
        super().__init__()
        f = num_filters  # default 96 from paper's best topology

        # Encoder (4 layers as per paper's best configuration)
        self.e1 = encoder_block(1, f)
        self.e2 = encoder_block(f, f * 2)
        self.e3 = encoder_block(f * 2, f * 4)
        self.e4 = encoder_block(f * 4, f * 8)
        #------------------------------------#
        #          Bottleneck                #
        #------------------------------------#
        self.bottleneck = nn.Sequential(
            nn.Conv2d(f * 8, f * 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(f * 16),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5)
        )
        #-------------------------------#
        # Decoder with skip connections #
        #-------------------------------#
        self.d1 = decoder_block(f * 16, f * 8)
        self.d2 = decoder_block(f * 8,  f * 4)
        self.d3 = decoder_block(f * 4,  f * 2)
        self.d4 = decoder_block(f * 2,  f)
        
        #-----------------------------------------------------------------#
        # Final 1x1 conv → num_classes channels (softmax handled by loss) #
        #-----------------------------------------------------------------#
        self.outputs = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        s1, p1 = self.e1(x)
        s2, p2 = self.e2(p1)
        s3, p3 = self.e3(p2)
        s4, p4 = self.e4(p3)

        b = self.bottleneck(p4)

        d1 = self.d1(b, s4)
        d2 = self.d2(d1, s3)
        d3 = self.d3(d2, s2)
        d4 = self.d4(d3, s1)

        return self.outputs(d4)        # [B, 3, H, W]

#------------------------------------------------------------------------------#
#                         Metrics (mIoU)
#------------------------------------------------------------------------------#
def compute_miou(preds, targets, num_classes=3):
    """
    Compute mean Intersection over Union.
    preds: [B,H,W] with class indices
    targets: [B,H,W] with class indices
    """
    ious = []
    for cls in range(num_classes):
        pred_mask = (preds == cls)
        target_mask = (targets == cls)
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item()
        if union == 0:
            continue
        ious.append(intersection / union)
    return float(np.mean(ious)) if ious else 0.0

def compute_pixel_accuracy(preds, targets):
    return (preds == targets).float().mean().item()

#------------------------------------------------------------------------------#
#                         Weight Initialization
#------------------------------------------------------------------------------#
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight.data, nonlinearity='relu')
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

#------------------------------------------------------------------------------#
#                         Validation
#------------------------------------------------------------------------------#
def validate(model, val_loader, num_classes=3):
    model.eval()
    total_miou = 0.0
    total_acc  = 0.0
    n_batches  = 0

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs  = imgs.to(device)
            masks = masks.to(device).squeeze(1).long()  # [B,H,W]

            logits = model(imgs)
            preds  = torch.argmax(logits, dim=1)

            total_miou += compute_miou(preds, masks, num_classes)
            total_acc  += compute_pixel_accuracy(preds.float(), masks.float())
            n_batches  += 1

    model.train()
    return total_miou / max(n_batches, 1), total_acc / max(n_batches, 1)

#------------------------------------------------------------------------------#
#                         Class-Weighted Loss
#------------------------------------------------------------------------------#
def compute_class_weights(dataset, num_classes=3):
    """Median-frequency balancing as described in the paper."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for i in range(len(dataset)):
        _, mask = dataset[i]
        m = mask.squeeze(0).numpy()
        for c in range(num_classes):
            counts[c] += (m == c).sum()

    # Median frequency balancing: weight_c = median(freq) / freq_c
    freqs = counts / counts.sum()
    median_freq = np.median(freqs)
    weights = median_freq / np.clip(freqs, 1e-8, None)
    weights = weights / weights.sum() * num_classes  # normalize
    return torch.tensor(weights, dtype=torch.float32)

#------------------------------------------------------------------------------#
#                         Save Prediction Visuals
#------------------------------------------------------------------------------#
def save_sample_images(real_A, pred, real_B=None, idx=0, save_dir='samples'):
    os.makedirs(save_dir, exist_ok=True)

    real_A = real_A[0, 0].cpu().numpy()
    pred   = pred[0].cpu().numpy()

    # Normalize input to [0,255]
    input_img = ((real_A - real_A.min()) /
                 max(real_A.max() - real_A.min(), 1e-8) * 255).astype(np.uint8)
    Image.fromarray(input_img).save(os.path.join(save_dir, f'input_{idx}.png'))

    # Color map: 0=Background (cyan-blue), 1=Character (blue), 2=Shirorekha (brown)
    color_map = {
        0: [220, 240, 255],   # Background
        1: [30, 60, 180],     # Character
        2: [150, 90, 30],     # Shirorekha
    }
    color_pred = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for val, color in color_map.items():
        color_pred[pred == val] = color
    Image.fromarray(color_pred).save(os.path.join(save_dir, f'pred_{idx}.png'))

    if real_B is not None:
        real_B = real_B[0, 0].cpu().numpy()
        color_gt = np.zeros((*real_B.shape, 3), dtype=np.uint8)
        for val, color in color_map.items():
            color_gt[real_B == val] = color
        Image.fromarray(color_gt).save(os.path.join(save_dir, f'gt_{idx}.png'))

#------------------------------------------------------------------------------#
#                         Removal Utility
#------------------------------------------------------------------------------#
def remove_shirorekha(model, img_tensor):
    """
    Given a grayscale image tensor [1,1,H,W], return the image with
    shirorekha pixels set to the background (white = 1.0).
    """
    model.eval()
    with torch.no_grad():
        logits = model(img_tensor.to(device))
        preds  = torch.argmax(logits, dim=1)          # [1,H,W]
    out = img_tensor.clone()
    out[preds.unsqueeze(1) == 2] = 1.0                # class 2 = shirorekha
    model.train()
    return out

#------------------------------------------------------------------------------#
#                         Main Training Loop
#------------------------------------------------------------------------------#
def train_shirorekha_net():
    # Hyperparameters (paper defaults)
    batch_size = 8
    epochs     = 100
    lr         = 1e-3
    weight_decay = 5e-4
    patience   = 10
    num_classes = 3

    # Transformations (paper pre-processing)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))         # zero-centering
    ])

    # Dataset — expect img_dir / mask_dir with paired files
    dataset = ShirorekhaDataset(
        img_dir=r"C:\Users\Idrees Bhat\Desktop\Dataset\image",
        mask_dir=r"C:\Users\Idrees Bhat\Desktop\Dataset\mask",
        transform=transform
    )

    # Split: 60:20:20 (train:val:test) — paper's best performing ratio
    n_total = len(dataset)
    n_train = int(0.60 * n_total)
    n_val   = int(0.20 * n_total)
    n_test  = n_total - n_train - n_val

    train_set, val_set, test_set = torch.utils.data.random_split(dataset, [n_train, n_val, n_test])

    train_loader = DataLoader(train_set, batch_size=batch_size,shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_set,   batch_size=batch_size,shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,shuffle=False, num_workers=2)
    
    #----------------------------#
    #           Model            #
    #----------------------------#
    model = ShirorekhaNet(num_filters=96, num_classes=num_classes).to(device)
    model.apply(weights_init)

    # Class weights via median-frequency balancing
    class_weights = compute_class_weights(train_set, num_classes).to(device)
    print("Class weights (Background, Character, Shirorekha):", class_weights.cpu().numpy())

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    #------------------------------------#
    # Training loop with early stopping  #
    #------------------------------------#
    best_miou   = 0.0
    no_improve  = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_idx, (imgs, masks) in enumerate(train_loader):
            imgs  = imgs.to(device)
            masks = masks.to(device).squeeze(1).long()   # [B,H,W]

            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Batch [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f}")

            # Save a visual sample occasionally
            if batch_idx % 50 == 0 and batch_idx > 0:
                with torch.no_grad():
                    preds = torch.argmax(model(imgs), dim=1)
                save_sample_images(imgs, preds, masks,
                                   f"epoch{epoch}_batch{batch_idx}")

        avg_loss = running_loss / len(train_loader)

        # Validation
        val_miou, val_acc = validate(model, val_loader, num_classes)
        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {avg_loss:.4f} | "
              f"Val mIoU: {val_miou:.4f} | Val Acc: {val_acc:.4f}")

        # Early stopping based on mIoU
        if val_miou > best_miou:
            best_miou = val_miou
            no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_miou': val_miou,
            }, "shirorekha_best.pth")
            print(f"  --> Best mIoU improved to {best_miou:.4f}. Checkpoint saved.")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    # Final evaluation on test set
    checkpoint = torch.load("shirorekha_best.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_miou, test_acc = validate(model, test_loader, num_classes)
    print(f"\n===== Final Test Results =====")
    print(f"Test mIoU: {test_miou:.4f} | Test Pixel Accuracy: {test_acc:.4f}")

    return model

#------------------------------------------------------------------------------#
#                         Demo: Remove Shirorekha
#------------------------------------------------------------------------------#
def demo_remove_shirorekha(model, image_path, save_path="shirorekha_removed.png"):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    img = Image.open(image_path).convert('L')
    tensor = transform(img).unsqueeze(0)

    # Predict and remove shirorekha pixels
    logits = model(tensor.to(device))
    preds  = torch.argmax(logits, dim=1)             # [1,H,W]
    removed = tensor.clone()
    removed[preds.unsqueeze(1) == 2] = 1.0           # white = background

    # Save visual comparison
    input_np   = ((tensor[0, 0].cpu().numpy() * 0.5 + 0.5) * 255).astype(np.uint8)
    removed_np = ((removed[0, 0].cpu().numpy() * 0.5 + 0.5) * 255).astype(np.uint8)
    pred_np    = preds[0].cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(input_np, cmap='gray');   axes[0].set_title('Input')
    axes[1].imshow(pred_np,  cmap='viridis');axes[1].set_title('Predicted Labels')
    axes[2].imshow(removed_np, cmap='gray'); axes[2].set_title('Shirorekha Removed')
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved removal comparison to {save_path}")

#------------------------------------------------------------------------------#
#                         Entry Point
#------------------------------------------------------------------------------#
if __name__ == "__main__":
    trained_model = train_shirorekha_net()
    # Optional demo — uncomment with a real image path:
    # demo_remove_shirorekha(trained_model, "path/to/word.png")