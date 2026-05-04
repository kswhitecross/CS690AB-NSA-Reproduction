"""HF-style modeling module: config, model, and attention implementations.

Importing `nsa.modeling.model` runs the AutoConfig / AutoModelForCausalLM
registrations, so `AutoModelForCausalLM.from_pretrained(<nsa-checkpoint>)`
works without `trust_remote_code` once this package is on sys.path.
"""
from nsa.modeling.config import NSAConfig
from nsa.modeling.model import NSAForCausalLM, NSAModel, build_config, build_model

__all__ = ["NSAConfig", "NSAForCausalLM", "NSAModel", "build_config", "build_model"]
