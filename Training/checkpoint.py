"""State-dict weights plus schema2 epoch-resume state, no pickle of model classes."""
from Functions.reproducibility import atomic_save
from Inference.core import load_model
