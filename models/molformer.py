"""MoLFormer featurizer: SMILES in, numbers out."""
import numpy as np

from models import baselines

_model = _tokenizer = None


def molformer(smiles, checkpoint='ibm-research/MoLFormer-XL-both-10pct', device='cuda'):
    """One vector per molecule. The encoder is frozen."""
    global _model, _tokenizer
    import torch
    if _model is None:
        from transformers import AutoModel, AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        _model = AutoModel.from_pretrained(checkpoint, deterministic_eval=True,
                                           trust_remote_code=True).to(device).eval()
    tokens = _tokenizer([smiles], padding=True, return_tensors='pt').to(device)
    with torch.no_grad():
        out = _model(**tokens)
    return out.pooler_output[0].float().cpu().numpy().astype(np.float32)


baselines.FEATURIZERS['molformer'] = molformer
