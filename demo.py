from pathlib import Path
import torch
from data import load_split, prepare, train_batch
from model import MiniLM

if __name__ == "__main__":
    root = Path("data/demo")
    prepare(root, demo=True)
    x, y = train_batch(load_split(root, "train"), 2, torch.Generator().manual_seed(42), 16)
    model = MiniLM().eval()
    with torch.no_grad():
        logits, aux, counts = model(x)
    print("Input:", x[0].tolist(), "Target:", y[0].tolist())
    print("Logits:", logits.shape, "Aux:", aux.item(), "Counts:", counts.shape)
