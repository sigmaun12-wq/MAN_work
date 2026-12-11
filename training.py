import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from model import MyDetector, transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Обучение на устройстве:", device)

train_data = ImageFolder(r"D:\MAN\dataset\train", transform=transform)
val_data = ImageFolder(r"D:\MAN\dataset\val", transform=transform)
print(f"Картинок: train={len(train_data)}, val={len(val_data)}")

train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=0)

ai_idx = train_data.class_to_idx["ai"]

model = MyDetector().to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)

best_acc = 0.0

for epoch in range(1, 26):
    model.train()
    total_loss = 0.0

    for images, raw_labels in train_loader:
        images = images.to(device)
        labels = (raw_labels == ai_idx).float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, raw_labels in val_loader:
            images = images.to(device)
            labels = (raw_labels == ai_idx).float().unsqueeze(1).to(device)
            preds = (model(images) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    print(f"Эпоха {epoch:2d}/25 | Loss: {total_loss / len(train_loader):.4f} | Точность на val: {acc:.1f}%")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), r"D:\MAN\my_model.pth")

print(f"Готово! Лучшая точность на val: {best_acc:.1f}%")