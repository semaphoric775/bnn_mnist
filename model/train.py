import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path

from bnn import BNN, BinarizeLinear

EPOCHS = 100
BATCH_SIZE = 256
LR = 1e-3
HIDDEN_SIZE = 320
PATIENCE = 10          # stop after this many epochs with no val improvement
OVERFIT_DELTA = 0.05   # stop if train-test gap grows beyond this for PATIENCE epochs
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_pm1_onehot(labels, num_classes=10):
    """Convert integer labels to ±1 one-hot targets."""
    targets = torch.full((labels.size(0), num_classes), -1.0, device=labels.device)
    targets.scatter_(1, labels.unsqueeze(1), 1.0)
    return targets


def square_hinge_loss(output, targets):
    return torch.mean(torch.sum(torch.clamp(1.0 - targets * output, min=0) ** 2, dim=1))


def clip_weights(model):
    for m in model.modules():
        if isinstance(m, BinarizeLinear):
            m.weight.data.clamp_(-1.0, 1.0)


def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(dim=1)
            correct += pred.eq(y).sum().item()
    return correct / len(loader.dataset)


def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # scale to [-1, 1]
    ])

    data_dir = Path(__file__).parent / "data"
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = BNN(hidden_size=HIDDEN_SIZE).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

    save_path = Path(__file__).parent / "bnn_mnist.pth"
    best_test_acc = 0.0
    no_improve = 0
    overfit_epochs = 0
    stopped_early = False

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            targets = to_pm1_onehot(y)

            optimizer.zero_grad()
            output = model(x)
            loss = square_hinge_loss(output, targets)
            loss.backward()
            optimizer.step()
            clip_weights(model)

            total_loss += loss.item() * x.size(0)

        train_acc = evaluate(model, train_loader)
        test_acc = evaluate(model, test_loader)
        avg_loss = total_loss / len(train_loader.dataset)
        gap = train_acc - test_acc

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            no_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1

        overfit_epochs = overfit_epochs + 1 if gap > OVERFIT_DELTA else 0

        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={avg_loss:.4f}  "
              f"train={train_acc*100:.2f}%  test={test_acc*100:.2f}%  "
              f"gap={gap*100:.2f}%  best={best_test_acc*100:.2f}%  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")
        scheduler.step()

        if no_improve >= PATIENCE:
            print(f"\nEarly stop: no val improvement for {PATIENCE} epochs.")
            stopped_early = True
            break
        if overfit_epochs >= PATIENCE:
            print(f"\nEarly stop: train-test gap > {OVERFIT_DELTA*100:.0f}% "
                  f"for {PATIENCE} consecutive epochs.")
            stopped_early = True
            break

    if not stopped_early:
        print(f"\nCompleted all {EPOCHS} epochs.")
    print(f"Best test acc: {best_test_acc*100:.2f}%  Model saved to {save_path}")


if __name__ == "__main__":
    main()
