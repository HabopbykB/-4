import torch.nn as nn

NAMES = ('CNN_SingleConv', 'CNN_MultiConv', 'CNN_Pool_BN')


def build(name, outputs):
    if name == NAMES[0]:
        return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(16*32*32, 32), nn.ReLU(), nn.Linear(32, outputs))
    if name == NAMES[1]:
        return nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(64*4*4, 64), nn.ReLU(), nn.Linear(64, outputs))
    if name == NAMES[2]:
        layers = []
        for a,b in [(3,16),(16,32),(32,64)]:
            layers += [nn.Conv2d(a,b,3,padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*4*4, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, outputs))
    raise ValueError(name)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
