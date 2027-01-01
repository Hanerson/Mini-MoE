import tempfile
import unittest
from pathlib import Path

import torch
from data import encode, load_split, prepare, train_batch, validation_batches
from model import MiniLM


class Stub(torch.nn.Module):
    """Interface fixture only. No expert routing."""
    def __init__(self, dim, hidden, num_experts, top_k):
        super().__init__()
        self.k = top_k

    def forward(self, x):
        return x, x.new_tensor(0.5), x.new_tensor([x.size(0)*x.size(1)*self.k,0,0,0],
                                                 dtype=torch.long)


class Core(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "moe.py").exists(),
                         "Waiting for role B's moe.py")
    @torch.no_grad()
    def test_real_moe(self):
        for k in (1, 2):
            logits, aux, counts = MiniLM(k).eval()(torch.arange(32).view(2, 16))
            self.assertEqual(logits.shape, (2, 16, 257))
            self.assertEqual(aux.shape, ())
            self.assertTrue(torch.isfinite(aux))
            self.assertEqual(counts.sum(1).tolist(), [32*k]*4)

    def test_data(self):
        self.assertEqual(list(encode([b"AB<|endoftext|>"], 1)), [65,66,256])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root, True)
            ids = load_split(root, "train")
            def sample():
                return train_batch(ids, 2, torch.Generator().manual_seed(42))
            x, y = sample()
            self.assertTrue(torch.equal(x, sample()[0]))
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
            (root / "train.bin").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load_split(root, "train")

    def test_validation(self):
        batches = list(validation_batches(torch.arange(15), 2, 4))
        self.assertEqual([len(x) for x, _ in batches], [2, 1])
        self.assertTrue(torch.equal(torch.cat([y for _, y in batches]).flatten(),
                                    torch.arange(1, 13)))

    @torch.no_grad()
    def test_models(self):
        ids = torch.arange(32).view(2, 16)
        changed = ids.clone()
        changed[:, 8:] = 256
        for k in (0, 1, 2):
            model = MiniLM(k, moe_factory=Stub).eval()
            logits, aux, counts = model(ids)
            self.assertEqual(logits.shape, (2, 16, 257))
            self.assertEqual(aux.shape, ())
            self.assertEqual(aux.item(), 0.5 if k else 0)
            self.assertEqual(counts.shape, (4, 4))
            self.assertEqual(counts.sum(1).tolist(), [32*k]*4)
            torch.testing.assert_close(logits[:, :8], model(changed)[0][:, :8])
            with self.assertRaises(ValueError):
                model(torch.zeros(2, 129, dtype=torch.long))
