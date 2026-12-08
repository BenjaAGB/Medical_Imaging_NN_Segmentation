from .registry import build_model

def create(config):return build_model(config|{"model":"pelvinext_bottleneck_attention"})
