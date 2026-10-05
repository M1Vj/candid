"""P04 probe: what ships on a fresh Colab GPU VM (torch/transformers/datasets)."""
import sys
print("python", sys.version.split()[0])
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except ImportError as e:
    print("torch MISSING", e)
try:
    import transformers
    print("transformers", transformers.__version__)
except ImportError as e:
    print("transformers MISSING", e)
try:
    import datasets
    print("datasets", datasets.__version__)
except ImportError as e:
    print("datasets MISSING", e)
try:
    import numpy
    print("numpy", numpy.__version__)
except ImportError as e:
    print("numpy MISSING", e)
