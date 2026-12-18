"""Bộ ký tự & mã hoá / giải mã CTC (lớp 0 = blank)."""
import numpy as np


class Charset:
    def __init__(self, chars):
        assert len(set(chars)) == len(chars), "charset có ký tự trùng"
        self.chars = chars
        self.blank = 0
        self.idx = {c: i + 1 for i, c in enumerate(chars)}

    @property
    def num_classes(self):
        return len(self.chars) + 1  # + blank

    def encode(self, text):
        try:
            return [self.idx[c] for c in text]
        except KeyError as e:
            raise ValueError(f"Ký tự {e} không có trong charset: {text!r}") from None

    def decode_ids(self, ids):
        """Greedy CTC: gộp ký tự lặp liên tiếp rồi bỏ blank."""
        out, prev = [], None
        for i in ids:
            if i != prev and i != self.blank:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)

    def decode_logits(self, logits):
        """logits: (T, B, K) tensor hoặc ndarray → list[str]."""
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        best = np.asarray(logits).argmax(-1).T  # (B, T)
        return [self.decode_ids(row.tolist()) for row in best]
