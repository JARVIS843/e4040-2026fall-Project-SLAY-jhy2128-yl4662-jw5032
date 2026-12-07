"""Train, resume, or smoke-test one or more paper configurations."""

import argparse
import csv
from itertools import islice
import json
import os
from pathlib import Path
import random
import time

from filelock import FileLock, Timeout
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import build_loaders
from .experiments import EXPERIMENTS, GROUPS, learning_rate, survival_at_epoch
from .model import build_model


FIELDS = (
    "epoch", "step", "event", "lr", "train_loss", "val_error", "test_error",
    "gradient_mean", "epoch_seconds", "active_blocks", "train_examples",
    "final_survival", "expected_active_blocks", "optimizer_steps", "block_executions",
    "block_execution_counts", "training_seconds",
)


def atomic_write(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write(temporary)
    temporary.replace(path)


def save_json(path, value):
    atomic_write(path, lambda target: target.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    ))


def save_csv(path, rows):
    def write(target):
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write(path, write)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rng_state(loaders, device):
    return dict(
        python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        loaders=[loader.generator.get_state() for loader in loaders if loader is not None],
    )


def restore_rng(state, loaders, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    for loader, generator_state in zip((item for item in loaders if item is not None), state["loaders"], strict=True):
        loader.generator.set_state(generator_state)


def synthetic_loaders(dataset, batch_size, eval_batch_size, batch_limit, seed, pin_memory):
    size = 224 if dataset == "imagenet" else 32
    classes = {"imagenet": 1000, "cifar100": 100}.get(dataset, 10)
    generator = torch.Generator().manual_seed(seed)

    def make(phase, phase_batch_size):
        examples = phase_batch_size * batch_limit
        data = TensorDataset(
            torch.rand(examples, 3, size, size, generator=generator),
            torch.randint(classes, (examples,), generator=generator),
        )
        return DataLoader(data, batch_size=phase_batch_size, pin_memory=pin_memory,
                          generator=torch.Generator().manual_seed(seed + phase))

    return (
        make(0, batch_size), make(1, eval_batch_size),
        None if dataset == "imagenet" else make(2, eval_batch_size),
    )


def transfer(tensor, device, *, images=False):
    if images and device.type == "cuda":
        return tensor.to(device, non_blocking=True, memory_format=torch.channels_last)
    return tensor.to(device, non_blocking=True)


@torch.inference_mode()
def error_rate(model, loader, device, limit):
    model.eval()
    wrong = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    for inputs, labels in islice(loader, limit):
        logits = model(transfer(inputs, device, images=True))
        wrong += logits.argmax(1).ne(transfer(labels, device)).sum()
        total += labels.numel()
    return 100 * wrong.item() / total


def train_case(name, args, device, case_dir):
    config = EXPERIMENTS[name]
    temporal = "survival_time_schedule" in config
    dataset = config["dataset"]
    is_image = dataset == "imagenet"
    smoke = args.smoke_steps is not None
    epochs = args.smoke_epochs if smoke else config["epochs"]
    batch_size = args.batch_size or (min(config["batch_size"], 8) if smoke else config["batch_size"])
    micro_batch = args.micro_batch_size or batch_size
    eval_batch = args.eval_batch_size or min(micro_batch, batch_size)
    if micro_batch > batch_size:
        raise ValueError("--micro-batch-size cannot exceed the batch size")
    data_dir = (args.imagenet_dir if is_image and args.imagenet_dir else args.data_dir / dataset).resolve()
    last_path = case_dir / "last.pt"
    summary_path = case_dir / "summary.json"
    run_config = dict(
        experiment=name, config=config, seed=args.seed, split_seed=args.split_seed, protocol=args.protocol,
        smoke=smoke, synthetic=args.synthetic, imagenet_subset=args.imagenet_subset, limit=args.smoke_steps,
        epochs=epochs, batch_size=batch_size,
        micro_batch_size=micro_batch, eval_batch_size=eval_batch, workers=args.workers, cpu_threads=args.cpu_threads,
        deterministic=args.deterministic, device=str(device), data_dir=str(data_dir),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    if last_path.is_file() and not args.resume:
        raise ValueError(f"{last_path} exists. Use --resume or choose another --runs-dir or --seed.")
    if args.resume and not last_path.is_file():
        raise ValueError(f"Checkpoint missing: {last_path}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    pin_memory = device.type == "cuda"
    if args.synthetic:
        loaders = synthetic_loaders(dataset, batch_size, eval_batch, args.smoke_steps, args.seed, pin_memory)
    else:
        loaders = build_loaders(
            dataset, data_dir, batch_size, workers=args.workers, seed=args.seed,
            download=args.download and not is_image, pin_memory=pin_memory, eval_batch_size=eval_batch,
            augmentation=config["augmentation"], split_seed=args.split_seed,
            **({"imagenet_subset": True} if is_image and args.imagenet_subset else {}),
        )
    train_loader, valid_loader, test_loader = loaders
    print(f"{name}: {device}; splits " + "/".join(str(len(item.dataset)) for item in loaders if item is not None), flush=True)
    model = build_model(dataset, config["depth"], survival_at_epoch(config, 1), config["schedule"]).to(device)
    if pin_memory:
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["base_lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"], nesterov=True, foreach=True)
    criterion = nn.CrossEntropyLoss()
    grad_parameter = model.blocks[0].residual[0].weight
    torch7 = args.protocol == "torch7"
    train_log, start_epoch, step = [], 1, 0
    elapsed_seconds = training_seconds = 0.0
    best, best_weights = None, None

    if args.resume:
        # Checkpoints contain RNG states and are loaded only from this local run directory.
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        previous_config = state["run_config"]
        previous_config.setdefault("cpu_threads", 4)
        previous_config.setdefault("imagenet_subset", False)
        if previous_config != run_config:
            raise ValueError("Resume requires the original training arguments and environment.")
        model.load_state_dict(state["model"])
        if temporal:
            model.set_survival(survival_at_epoch(config, state["epoch"]), config["schedule"])
            expected = dict(epoch=state["epoch"], final_survival=survival_at_epoch(config, state["epoch"]),
                            probabilities=list(model.survival_probabilities))
            if state.get("survival_state") != expected:
                raise ValueError("Checkpoint survival metadata disagrees with its epoch/configuration.")
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], loaders, device)
        train_log, start_epoch, step = state["metrics"], state["epoch"] + 1, state["step"]
        best, best_weights = state["best"], state["best_weights"]
        elapsed_seconds, training_seconds = state["elapsed_seconds"], state["training_seconds"]

    save_json(case_dir / "config.json", run_config)
    eval_interval = config["validation_interval"]

    def evaluate(epoch, event):
        nonlocal best, best_weights
        val = error_rate(model, valid_loader, device, args.smoke_steps)
        test = None if test_loader is None else error_rate(model, test_loader, device, args.smoke_steps)
        row = dict(epoch=epoch, step=step, event=event, val_error=val, test_error=test)
        if temporal:
            row["final_survival"] = survival_at_epoch(config, epoch)
        if not is_image and (best is None or val < best["val_error"]):
            best = row.copy()
            best_weights = {key: tensor.detach().to(device="cpu", copy=True)
                            for key, tensor in model.state_dict().items()}
        model.train()
        return row

    for epoch in range(start_epoch, epochs + 1):
        if temporal:
            model.set_survival(survival_at_epoch(config, epoch), config["schedule"])
        epoch_start = time.perf_counter()
        segment_start = epoch_start
        active_seconds = 0.0
        lr = learning_rate(config, epoch, args.protocol)
        optimizer.param_groups[0]["lr"] = lr
        model.train()
        stats = torch.zeros(2, device=device)
        examples = updates = active = 0
        block_counts = [0] * len(model.blocks) if temporal else None
        for inputs, labels in islice(train_loader, args.smoke_steps):
            optimizer.zero_grad(set_to_none=not torch7)
            mask = model.sample_mask()
            active += sum(mask)
            if temporal:
                for index, executed in enumerate(mask):
                    block_counts[index] += int(executed)
            size = labels.numel()
            for images, targets in zip(inputs.split(micro_batch), labels.split(micro_batch), strict=True):
                logits = model(transfer(images, device, images=True), mask=mask)
                loss = criterion(logits, transfer(targets, device)) * (targets.numel() / size)
                loss.backward()
                stats[0] += loss.detach() * size

            if grad_parameter.grad is not None:
                stats[1] += grad_parameter.grad.detach().abs().mean()
            if torch7:
                for parameter in model.parameters():
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
            optimizer.step()
            examples += size
            updates += 1
            step += 1

            if eval_interval and step % eval_interval == 0:
                synchronize(device)
                active_seconds += time.perf_counter() - segment_start
                train_log.append(evaluate(epoch, "interval"))
                segment_start = time.perf_counter()

        synchronize(device)
        active_seconds += time.perf_counter() - segment_start
        loss_total, gradient_total = stats.tolist()
        if not eval_interval or smoke:
            row = evaluate(epoch, "epoch")
        else:
            row = dict(epoch=epoch, step=step, event="epoch")
        epoch_seconds = time.perf_counter() - epoch_start
        training_seconds += active_seconds
        elapsed_seconds += epoch_seconds
        row.update(lr=lr, train_loss=loss_total / examples, gradient_mean=gradient_total / updates,
                   epoch_seconds=epoch_seconds, active_blocks=active / updates, train_examples=examples)
        if temporal:
            row.update(expected_active_blocks=sum(model.survival_probabilities), optimizer_steps=updates,
                       block_executions=active, block_execution_counts=json.dumps(block_counts),
                       training_seconds=active_seconds)
        train_log.append(row)
        state = dict(run_config=run_config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=rng_state(loaders, device), metrics=train_log, epoch=epoch, step=step,
                     best=best, best_weights=best_weights, elapsed_seconds=elapsed_seconds,
                     training_seconds=training_seconds)
        if temporal:
            state["survival_state"] = dict(epoch=epoch, final_survival=survival_at_epoch(config, epoch),
                                          probabilities=list(model.survival_probabilities))
        atomic_write(last_path, lambda target: torch.save(state, target))
        save_csv(case_dir / "metrics.csv", train_log)
        error = row.get("val_error")
        score = f", val error={error:.2f}%" if error is not None else ""
        print(f"  epoch {epoch}/{epochs}: loss={row['train_loss']:.4f}{score}, "
              f"active={row['active_blocks']:.1f}/{len(mask)}, {epoch_seconds:.2f}s", flush=True)

    save_csv(case_dir / "metrics.csv", train_log)
    selected = train_log[-1] if is_image else best
    epoch90 = None
    if is_image:
        epoch90 = next((row["val_error"] for row in train_log if row["epoch"] == 90), None)
    if best_weights is not None:
        best_checkpoint = best_weights
        if temporal:
            from .model import survival_probabilities

            q = survival_at_epoch(config, selected["epoch"])
            best_checkpoint = dict(model=best_weights, run_config=run_config, epoch=selected["epoch"],
                                   survival_state=dict(epoch=selected["epoch"], final_survival=q,
                                       probabilities=list(survival_probabilities(len(model.blocks), q, config["schedule"]))))
        atomic_write(case_dir / "best.pt", lambda target: torch.save(best_checkpoint, target))
    summary = dict(
        selected_error=selected["val_error"] if is_image else selected["test_error"],
        selected_val_error=selected["val_error"], selected_epoch=selected["epoch"], best_step=selected["step"],
        epoch90_error=epoch90, elapsed_seconds=elapsed_seconds, training_seconds=training_seconds,
        protocol=args.protocol, smoke=smoke, synthetic=args.synthetic,
    )
    if temporal:
        summary.update(completed_epochs=epochs, selected_final_survival=survival_at_epoch(config, selected["epoch"]),
                       evaluation_scaling=config["evaluation_scaling"],
                       total_block_executions=sum(row["block_executions"] for row in train_log if row["event"] == "epoch"))
    save_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", action="append", choices=EXPERIMENTS, metavar="NAME",
                        help="Select an experiment by name. Use --list to see the available names.")
    parser.add_argument("--group", action="append", choices=(*GROUPS, "all"))
    parser.add_argument("--list", action="store_true", help="Print the resolved experiment matrix and exit.")
    parser.add_argument("--protocol", choices=("paper", "torch7"), default="paper")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--imagenet-subset", action="store_true",
                        help="Allow a class-organized ImageNet subset only for smoke tests.")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--download", action="store_true", help="Download missing CIFAR/SVHN archives with torchvision.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--smoke-steps", type=int, help="Limit training and each evaluation to this many batches per epoch.")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--synthetic", action="store_true", help="Use generated inputs for a smoke test.")
    args = parser.parse_args()
    names = list(args.experiment or [])
    for group in args.group or []:
        names.extend(EXPERIMENTS if group == "all" else GROUPS[group])
    names = list(dict.fromkeys(names))
    if args.list:
        print(json.dumps({name: EXPERIMENTS[name] for name in names or EXPERIMENTS}, indent=2))
        return
    if not names:
        parser.error("Specify --experiment, --group, or --list.")
    if args.synthetic and args.smoke_steps is None:
        parser.error("--synthetic requires --smoke-steps.")
    if args.imagenet_subset and (not args.smoke_steps or not args.imagenet_dir or args.synthetic):
        parser.error("--imagenet-subset requires --smoke-steps, --imagenet-dir, and real images.")
    for field in ("batch_size", "micro_batch_size", "eval_batch_size", "smoke_steps", "smoke_epochs", "cpu_threads"):
        value = getattr(args, field)
        if value is not None and value < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive.")
    if args.workers < 0 or not 0 <= args.seed < 2**32 or not 0 <= args.split_seed < 2**32:
        parser.error("Workers and seeds must be nonnegative, and seeds must fit in 32 bits.")
    args.runs_dir = args.runs_dir or (Path("runs") / "smoke" if args.smoke_steps else Path("runs"))
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    requested = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error(f"Device unavailable: {device}")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in names:
        case_dir = args.runs_dir / name / f"seed-{args.seed}"
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(case_dir / ".lock", timeout=0):
                train_case(name, args, device, case_dir)
        except Timeout:
            parser.exit(1, f"Another process is using {case_dir}\n")


if __name__ == "__main__":
    main()
