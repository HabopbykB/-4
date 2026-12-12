from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
RESULTS_DIR = ROOT / 'results'
SEED = 42
BINARY_SUPERCLASS = 'fish'
MULTICLASS = ('ray', 'shark', 'trout')
MULTILABEL = ('clock', 'plain', 'spider')
SUPERCLASSES = ('household_electrical_devices', 'large_natural_outdoor_scenes', 'non-insect_invertebrates')
TASKS = ('binary', 'multiclass_cat', 'multiclass_onehot', 'multilabel')
URL = 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'
MD5 = 'eb9058c3a382ffc7106e4002c42a8d85'
