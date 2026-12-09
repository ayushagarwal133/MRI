"""src/models package -- public API.

The rest of the codebase imports `build_model` and `model_logits` THROUGH
this package (the trainer uses `from ..models import build_model`, the
scripts use `from src.models import ...`). A package only re-exports what
its __init__ imports, so this file must list the public API. The other
__init__.py files stay empty -- nothing imports through those doors."""

from .cnn import SimpleCNNBody, ResNetBody, CNNClassifier, build_cnn_backbone
from .vit import TinyViT, ViTClassifier, build_vit_backbone
from .fusion import CrossAttentionFusion, ConcatFusion
from .cafnet import CAFNet, ConcatHybrid, build_model, model_logits