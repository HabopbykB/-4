import copy
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from config import SEED
from src.models.cnn_models import NAMES, build, parameter_count
from src.evaluation.metrics import accuracy


def fit_cnn(task, epochs, batch_size, device):
    binary = task.name == 'binary'
    multilabel = task.name == 'multilabel'
    onehot = task.name == 'multiclass_onehot'
    outputs = 1 if binary else (6 if multilabel else 3)
    mean = task.x_train.mean(axis=(0,1,2), dtype=np.float64) / 255
    std = np.maximum(task.x_train.std(axis=(0,1,2), dtype=np.float64) / 255, 1e-6)
    def loader(x, y, shuffle=False):
        xx = torch.from_numpy(np.ascontiguousarray(x.transpose(0,3,1,2)))
        yy = torch.from_numpy(y)
        return DataLoader(TensorDataset(xx, yy), batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(SEED))
    tr = loader(task.x_train, task.y_train, True)
    va = loader(task.x_val, task.y_val)
    te = loader(task.x_test, task.y_test)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)[None,:,None,None]
    std_t = torch.tensor(std, dtype=torch.float32, device=device)[None,:,None,None]
    def loss_fn(z, y):
        if binary:
            return nn.functional.binary_cross_entropy_with_logits(z[:,0], y.float())
        if multilabel:
            return nn.functional.binary_cross_entropy_with_logits(z, y.float())
        if onehot:
            return -(y.float() * nn.functional.log_softmax(z, dim=1)).sum(1).mean()
        return nn.functional.cross_entropy(z, y.long())
    def decode(z):
        if binary:
            return (z[:,0] >= 0).long()
        if multilabel:
            return (z >= 0).long()
        a = z.argmax(1)
        return nn.functional.one_hot(a, 3) if onehot else a
    def evaluate(model, dl, opt=None):
        model.train(opt is not None)
        ys, ps, total = [], [], 0.
        with torch.set_grad_enabled(opt is not None):
            for x, y in dl:
                x = (x.to(device, dtype=torch.float32)/255 - mean_t)/std_t
                y = y.to(device)
                z = model(x)
                loss = loss_fn(z, y)
                if opt is not None:
                    opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item()*len(y)
                ys.append(y.cpu().numpy()); ps.append(decode(z.detach()).cpu().numpy())
        y, p = np.concatenate(ys), np.concatenate(ps)
        return total/len(y), accuracy(y,p), p
    for name in NAMES:
        start = time.perf_counter()
        torch.manual_seed(SEED)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
        tr = loader(task.x_train, task.y_train, True)
        model = build(name, outputs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        history, best, best_score, best_epoch = [], None, -1, 0
        for epoch in range(1, epochs+1):
            tl, ta, _ = evaluate(model, tr, opt)
            vl, v_a, _ = evaluate(model, va)
            history.append({'epoch':epoch,'train_loss':tl,'train_accuracy':ta,'val_loss':vl,'val_accuracy':v_a})
            if v_a > best_score:
                best_score, best_epoch = v_a, epoch
                best = copy.deepcopy(model.state_dict())
        model.load_state_dict(best)
        _, _, pred = evaluate(model, te)
        yield name, pred, best_score, {'lr': .001, 'batch_size':batch_size,'epochs':epochs,'best_epoch':best_epoch}, time.perf_counter()-start, parameter_count(model), history
