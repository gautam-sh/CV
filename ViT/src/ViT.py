import torch
import torchvision
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch.utils.data as dataloader
import torch.nn as nn


transformation_ops = transforms.Compose([transforms.ToTensor()])

train_dataset = torchvision.datasets.CIFAR10(root='../data', train=True, transform=transformation_ops, download=True)
val_dataset = torchvision.datasets.CIFAR10(root='../data', train=False, transform=transformation_ops, download=True)

train_loader = dataloader.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
val_loader = dataloader.DataLoader(dataset=val_dataset, batch_size=64, shuffle=False)

# Variables
batch_size = 64
num_classes = 10
num_channels = 3
img_size = 32
patch_size = 4
patch_num = (img_size // patch_size) ** 2
attention_head = 4
embed_dim = 64
transformer_blocks = 4
mlp_nodes = 128
learning_rate = 3e-4
epochs = 10


# Patch Embedding
class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(num_channels, embed_dim, kernel_size = patch_size, stride = patch_size)

    def forward(self, x):
        x = self.patch_embed(x)  # (B, E, H/P, W/P)
        x = x.flatten(2)  # (B, E, N)
        x = x.transpose(1, 2)  # (B, N, E)
        return x
    

# Transformer Encoder
class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.multi_head_attention = nn.MultiheadAttention(embed_dim, attention_head, batch_first=True)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_nodes),
            nn.GELU(),
            nn.Linear(mlp_nodes, embed_dim)
        )

    def forward(self, x):
        residual1 = x
        x = self.layer_norm1(x)
        x = self.multi_head_attention(x, x, x)[0] # Self-attention
        x = x + residual1  # Residual connection

        residual2 = x
        x = self.layer_norm2(x)
        x = self.mlp(x) # MLP
        x = x + residual2  # Residual connection
        return x
    

# MLP
class MLP_Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.mlp_head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.layer_norm1(x)
        x = self.mlp_head(x)
        return x

# Vision Transformer
class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = PatchEmbedding()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim)) # Class token for classification
        self.position_embedding = nn.Parameter(torch.randn(1, patch_num + 1, embed_dim)) # Position embedding
        self.transformer_blocks = nn.Sequential(*[TransformerEncoder() for _ in range(transformer_blocks)])
        self.mlp_head = MLP_Head()

    def forward(self, x):
        x = self.patch_embedding(x)  # (B, N, E)
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, E)
        x = torch.cat((cls_tokens, x), dim = 1) # (B, N+1, E)
        x = x + self.position_embedding  # Add position embedding
        x = self.transformer_blocks(x)  # (B, N+1, E)
        x = x[:, 0]  # Extract class token
        x = self.mlp_head(x)  # (B, num_classes)
        return x


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VisionTransformer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # Training Loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_epoch = 0
        total_epoch = 0
        print(f"\nEpoch {epoch+1}/{epochs}")

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct = (preds == labels).sum().item()
            accuracy = 100.0 * correct / labels.size(0)
            correct_epoch += correct
            total_epoch += labels.size(0)

            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx+1}, Loss: {loss.item():.4f}, Accuracy: {accuracy:.2f}%")

        epoch_accuracy = 100.0 * correct_epoch / total_epoch
        print(f"Epoch {epoch+1} completed. Total Loss + {total_loss:.4f}, Epoch Accuracy: {epoch_accuracy:.2f}%")


    # Validation Loop
    model.eval()
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)
    
    val_accuracy = 100.0 * correct_val / total_val
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Testing with a sample images
    model.eval()
    sample_images, sample_labels = next(iter(val_loader))
    sample_images, sample_labels = sample_images.to(device), sample_labels.to(device)
    with torch.no_grad():
        sample_outputs = model(sample_images)
        sample_preds = sample_outputs.argmax(dim=1)

    # Move to CPU for visualization
    sample_images = sample_images.cpu()
    sample_preds = sample_preds.cpu()
    sample_labels = sample_labels.cpu()

    # Visualize some sample predictions
    plt.figure(figsize=(12, 6))
    for i in range(8):
        plt.subplot(2, 4, i+1)
        plt.imshow(sample_images[i].permute(1, 2, 0))   # Convert from (C, H, W) to (H, W, C)
        plt.title(f"Pred: {sample_preds[i].item()}, True: {sample_labels[i].item()}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()