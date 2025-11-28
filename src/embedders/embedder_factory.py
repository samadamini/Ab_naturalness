def get_embedder(model_name, device='cpu', mlm_head=False, model_path=None):
    assert model_name.lower() in ['igbert', 'igbert_tuned', 'igbert_unpaired', "igt5", "igt5_tuned", "igt5_unpaired", "esm2", "esm2_tuned"]
    if model_name.lower().startswith('igbert'):
        from .igbert_embedder import IgBERTEmbedder
        return IgBERTEmbedder(device=device, name=model_name, mlm_head=mlm_head, model_path=model_path)
    elif model_name.lower().startswith('igt5'):
        from .igt5_embedder import IgT5Embedder
        return IgT5Embedder(device=device, name=model_name, mlm_head=mlm_head, model_path=model_path)
    elif model_name.lower().startswith('esm2'):
        from .esm_embedder import ESM2Embedder
        return ESM2Embedder(device=device, name=model_name, mlm_head=mlm_head, model_path=model_path)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
