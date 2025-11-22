import argparse
import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import torch.distributed as dist
from tqdm.auto import tqdm
from classifier import Classifier
from dataset import CIFAR10Dataset
from torch.utils.data.distributed import DistributedSampler

dataset_dir = "./data"
output_dir = "./output"
log_dir = output_dir
os.makedirs(log_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)
epochs = 300
save_checkpoint_step = 100
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

def str2bool(v):
    if isinstance(v, bool):
        return v
    lowered = v.lower()
    if lowered in {"yes", "true", "t", "1"}:
        return True
    if lowered in {"no", "false", "f", "0"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value")


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 Training")
    parser.add_argument("--use-val", type=str2bool, default=True, help="Whether to create a validation split")
    parser.add_argument("--val-size", type=int, default=1000, help="Number of samples reserved for validation when enabled")
    return parser.parse_args()


def main(args):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)

    full_dataset = CIFAR10Dataset(root=dataset_dir, train=True, download=False)
    train_dataset = full_dataset
    val_dataset = None
    val_sampler = None
    if args.use_val and args.val_size > 0:
        val_size = min(args.val_size, len(full_dataset) - 1)
        train_size = len(full_dataset) - val_size
        generator = torch.Generator()
        generator.manual_seed(42)
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size], generator=generator
        )
        val_sampler = DistributedSampler(val_dataset, shuffle=False)

    sampler = DistributedSampler(train_dataset, shuffle=True)
    dataloader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=128, 
        sampler=sampler,
        num_workers=4,
        pin_memory=True
        )
    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=256,
            sampler=val_sampler,
            num_workers=4,
            pin_memory=True,
        )
    model = Classifier(input_dim=3, output_dim=10, hidden_dim=128).to(device)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    loss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas = (0.9, 0.999), weight_decay=0.02)

    loss_record = []
    best_acc = 0.0
    if local_rank == 0:
        os.makedirs(f"{output_dir}/checkpoint", exist_ok=True)

    for epoch in range(epochs):
        model.train()
        sampler.set_epoch(epoch)
        if val_sampler is not None:
            val_sampler.set_epoch(epoch)
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", disable=local_rank!=0)
        running_loss = 0.0
        num_batches = 0
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss_value = loss(output, target)
            loss_value.backward()
            optimizer.step()
            running_loss += loss_value.item()
            num_batches += 1
            if local_rank == 0:
                pbar.set_postfix(loss=loss_value.item())
        epoch_loss = running_loss / max(1, num_batches)
        loss_record.append(epoch_loss)
        if local_rank == 0:
            print(f"Epoch {epoch+1}/{epochs}, loss {epoch_loss}")
            with open(f"{log_dir}/loss_log.txt", "a") as f:
                f.write(f"Epoch {epoch+1}/{epochs}, loss {epoch_loss}\n")
            if (epoch + 1) % save_checkpoint_step == 0:
                ckpt_path = f"{output_dir}/checkpoint/model_epoch_{epoch+1}.pth"
                torch.save(model.module.state_dict(), ckpt_path)

        if val_dataloader is not None:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for data, target in val_dataloader:
                    data = data.to(device)
                    target = target.to(device)
                    output = model(data)
                    pred = output.argmax(dim=1)
                    val_correct += (pred == target).sum().item()
                    val_total += target.size(0)
            stats = torch.tensor([val_correct, val_total], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            global_correct, global_total = stats.tolist()
            val_acc = (global_correct / global_total * 100) if global_total > 0 else 0.0
            if local_rank == 0:
                with open(f"{log_dir}/val_log.txt", "a") as f:
                    f.write(f"Epoch {epoch+1}/{epochs}, val_acc {val_acc:.4f}\n")
                if val_acc > best_acc:
                    best_acc = val_acc
                    torch.save(model.module.state_dict(), f"{output_dir}/checkpoint/model_best.pth")
            model.train()

    if local_rank == 0:
        # 保存
        torch.save(model.module.state_dict(), f"{output_dir}/checkpoint/model_final.pth")
        plt.plot(loss_record)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.savefig(f"{output_dir}/loss_plot.png")
        plt.close()

if __name__ == "__main__":
    cmd_args = parse_args()
    main(cmd_args)