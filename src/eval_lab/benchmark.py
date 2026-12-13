from statistics import median
from time import perf_counter_ns

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import Tensor, nn
from torch.nn import functional as F

SPARSITIES = (70, 80, 90)
BATCHES = (1, 64)
SEED = 42
EPOCHS = 10
TRAIN_BATCH = 128
LEARNING_RATE = 0.003
WARMUPS = 6
TRIALS = 30


def train() -> tuple[tuple[Tensor, ...], Tensor, Tensor]:
    """Fit one deterministic CPU reference on the bundled digits dataset."""
    torch.manual_seed(SEED)
    images, labels = load_digits(return_X_y=True)
    assert images.shape == (1797, 64)
    x, test_x, y, test_y = train_test_split(
        torch.tensor(images, dtype=torch.float32) / 16,
        torch.tensor(labels, dtype=torch.long),
        stratify=labels,
        random_state=SEED,
    )
    model = nn.Sequential(
        nn.Linear(64, 512, bias=False),
        nn.ReLU(),
        nn.Linear(512, 512, bias=False),
        nn.ReLU(),
        nn.Linear(512, 10, bias=False),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(x)).split(TRAIN_BATCH):
            optimizer.zero_grad()
            F.cross_entropy(model(x[indices]), y[indices]).backward()
            optimizer.step()
    return tuple(w.detach() for w in model.parameters()), test_x, test_y


def prune(weight: Tensor, percent: int) -> Tensor:
    assert percent in SPARSITIES
    count = round(weight.numel() * percent / 100)
    indices = weight.abs().flatten().topk(count, largest=False).indices
    result = weight.clone()
    result.view(-1)[indices] = 0
    return result


def forward(weights: tuple[Tensor, ...], x: Tensor) -> Tensor:
    for i, weight in enumerate(weights):
        if i:
            x = x.relu()
        if weight.layout == torch.sparse_csr:
            x = torch.sparse.mm(weight, x.T).T
        else:
            x = F.linear(x, weight)
    return x


@torch.inference_mode()
def benchmark(
    reference: tuple[Tensor, ...], x: Tensor, y: Tensor, percent: int, batch: int
) -> dict[str, float]:
    assert batch in BATCHES
    masked = tuple(prune(w, percent) for w in reference)
    sparse = tuple(w.to_sparse_csr() for w in masked)
    baseline = forward(reference, x)
    pruned = forward(sparse, x)
    torch.testing.assert_close(pruned, forward(masked, x), atol=1e-4, rtol=1e-4)

    inputs = x[:batch]
    torch.testing.assert_close(
        forward(sparse, inputs), forward(masked, inputs), atol=1e-4, rtol=1e-4
    )
    variants = (reference, masked, sparse)
    timings: list[list[float]] = [[], [], []]
    # Rotate order to distribute warm-up and clock drift across implementations.
    for step in range(WARMUPS + TRIALS):
        for offset in range(3):
            index = (step + offset) % 3
            start = perf_counter_ns()
            forward(variants[index], inputs)
            if x.is_cuda:
                torch.cuda.synchronize()
            if step >= WARMUPS:
                timings[index].append((perf_counter_ns() - start) / 1e6)

    dense_ms, masked_ms, csr_ms = map(median, timings)
    return {
        "dense_ms": dense_ms,
        "masked_ms": masked_ms,
        "csr_ms": csr_ms,
        "speedup": dense_ms / csr_ms,
        "speedup_vs_masked": masked_ms / csr_ms,
        "dense_accuracy": (baseline.argmax(1) == y).float().mean().item(),
        "pruned_accuracy": (pruned.argmax(1) == y).float().mean().item(),
    }
