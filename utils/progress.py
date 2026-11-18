"""Progress is observational: no random draws or changes to tensor math."""
from tqdm.auto import tqdm
from metrics import evaluate as _evaluate

class ProgressLoader:
    def __init__(self, loader, desc='evaluate', max_batches=None):
        self.loader, self.desc, self.max_batches = loader, desc, max_batches
        self.dataset = loader.dataset
    def __len__(self):
        return len(self.loader)
    def __iter__(self):
        total = len(self.loader) if self.max_batches is None else min(len(self.loader), self.max_batches)
        bar = tqdm(total=total, desc=self.desc, dynamic_ncols=True, mininterval=.5)
        delivered = 0
        try:
            for batch in self.loader:
                delivered += 1
                yield batch
                bar.update(1)
        finally:
            bar.update(delivered - bar.n)
            bar.close()

def evaluate(model, loader, device, threshold=.5, max_batches=None):
    return _evaluate(model, ProgressLoader(loader, max_batches=max_batches), device,
                     threshold=threshold, max_batches=max_batches)
