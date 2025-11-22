import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from classifier import Classifier
from dataset import CIFAR10Dataset

model_path = "./output/checkpoint/model_final.pth"
dataset_dir = "./data"
infer_visualize_path = "./output/infer_visualize"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(STD, device=tensor.device).view(-1, 1, 1)
    tensor = tensor * std + mean
    return tensor.clamp(0.0, 1.0)


def collect_samples(images, targets, preds, correct_samples, wrong_samples, correct_quota, wrong_quota):
    for idx in range(images.size(0)):
        if len(correct_samples) >= correct_quota and len(wrong_samples) >= wrong_quota:
            break
        is_correct = preds[idx] == targets[idx]
        if is_correct and len(correct_samples) < correct_quota:
            correct_samples.append((images[idx].cpu(), targets[idx].item(), preds[idx].item()))
        elif (not is_correct) and len(wrong_samples) < wrong_quota:
            wrong_samples.append((images[idx].cpu(), targets[idx].item(), preds[idx].item()))


def clear_png(directory):
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        return
    for filename in os.listdir(directory):
        if filename.endswith(".png"):
            os.remove(os.path.join(directory, filename))


def save_sample_images(correct_samples, wrong_samples, split_name, classes):
    split_dir = os.path.join(infer_visualize_path, split_name)
    correct_dir = os.path.join(split_dir, "correct")
    wrong_dir = os.path.join(split_dir, "wrong")
    clear_png(correct_dir)
    clear_png(wrong_dir)

    to_pil = transforms.ToPILImage()

    for idx, (img_tensor, target, pred) in enumerate(correct_samples):
        img = denormalize(img_tensor)
        filename = f"{idx:02d}_{classes[target]}" if classes else f"{idx:02d}_{target}"
        to_pil(img).save(os.path.join(correct_dir, f"{filename}.png"))

    for idx, (img_tensor, target, pred) in enumerate(wrong_samples):
        img = denormalize(img_tensor)
        label = classes[target] if classes else str(target)
        pred_label = classes[pred] if classes else str(pred)
        filename = f"{idx:02d}_gt-{label}_pred-{pred_label}"
        to_pil(img).save(os.path.join(wrong_dir, f"{filename}.png"))


def save_sample_grid(correct_samples, wrong_samples, split_name, classes):
    split_dir = os.path.join(infer_visualize_path, split_name)
    os.makedirs(split_dir, exist_ok=True)
    grid_path = os.path.join(split_dir, "summary.png")

    samples = correct_samples + wrong_samples
    if not samples:
        return

    cols = 4
    rows = 3
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    to_pil = transforms.ToPILImage()
    for ax_idx in range(rows * cols):
        ax = axes[ax_idx]
        if ax_idx < len(samples):
            img_tensor, target, pred = samples[ax_idx]
            img = to_pil(denormalize(img_tensor))
            ax.imshow(img)
            label = classes[target] if classes else str(target)
            pred_label = classes[pred] if classes else str(pred)
            title = f"GT:{label}\nPred:{pred_label}"
            ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"{split_name.capitalize()} Samples", fontsize=14)
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    fig.savefig(grid_path)
    plt.close(fig)


def evaluate(model, dataloader, device, split_name, classes):
    correct = 0
    total = 0
    correct_quota = 10
    wrong_quota = 2
    collected_correct = []
    collected_wrong = []

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc=f"Eval {split_name}"):
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            correct += (preds == targets).sum().item()
            total += targets.size(0)

            collect_samples(
                images.cpu(),
                targets.cpu(),
                preds.cpu(),
                collected_correct,
                collected_wrong,
                correct_quota,
                wrong_quota,
            )

    accuracy = correct / total * 100 if total > 0 else 0.0
    return accuracy, collected_correct, collected_wrong


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = CIFAR10Dataset(root=dataset_dir, train=True, download=False)
    val_dataset = CIFAR10Dataset(root=dataset_dir, train=False, download=False)

    model = Classifier(input_dim=3, output_dim=10, hidden_dim=128).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=256, shuffle=False, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4)

    classes = train_dataset.classes if hasattr(train_dataset, "classes") else [str(i) for i in range(10)]

    train_acc, train_correct, train_wrong = evaluate(model, train_loader, device, "train", classes)
    val_acc, val_correct, val_wrong = evaluate(model, val_loader, device, "val", classes)

    save_sample_images(train_correct, train_wrong, "train", classes)
    save_sample_grid(train_correct, train_wrong, "train", classes)
    save_sample_images(val_correct, val_wrong, "val", classes)
    save_sample_grid(val_correct, val_wrong, "val", classes)

    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Val Accuracy: {val_acc:.2f}%")


if __name__ == "__main__":
    main()