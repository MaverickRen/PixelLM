import numpy as np

class IoUMeter:
    """Collects gIoU (mean of per-example IoU) and cIoU (total intersection / total union)."""
    def __init__(self):
        self.ious = []
        self.inter = 0
        self.union = 0

    def add(self, pred, gt):
        pred = np.asarray(pred).astype(bool)
        gt = np.asarray(gt).astype(bool)
        inter = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()
        self.inter += inter
        self.union += union
        self.ious.append(1.0 if union == 0 else inter / union)

    def report(self):
        giou = float(np.mean(self.ious)) if self.ious else 0.0
        ciou = float(self.inter / max(self.union, 1))
        return giou, ciou, len(self.ious)

if __name__ == "__main__":
    # Self-test with fake masks: should print gIoU 0.5, cIoU 0.5, n=2
    m = IoUMeter()
    a = np.zeros((10, 10)); a[:5] = 1          # prediction: top half
    b = np.zeros((10, 10)); b[:, :5] = 1       # ground truth: left half
    m.add(a, a)                                # perfect match -> IoU 1.0
    m.add(a, b)                                # partial overlap -> IoU 1/3
    print(m.report())