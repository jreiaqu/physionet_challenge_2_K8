"""
encoder.py
==========
Carga el encoder SetTransformer congelado (best.pt, vendorizado en
sleepfm_vendor/checkpoints/) y expone la extracción de embeddings BAS por
ventana de 5s + el pooling por fase CAISR (`caisr_stage`, Familia F del
estudio de ablaciones) -- exactamente la representación que consumía
K8_bas_caisr_stage_both (src/sleepfm_clf/models/ablation.py::_stage_pool_np).

Replica generate_embeddings.py del pipeline offline: la señal resampleada se
trocea en bloques de `samples_per_chunk` (5 min "virtuales", ver config.json:
sampling_duration=5, sampling_freq=128 -> 38400 muestras/bloque), cada bloque
se subdivide en S sub-ventanas de `patch_size` muestras (640 -> S=60,
"5s virtuales" cada una) dentro del propio Tokenizer del encoder. El encoder
nunca se reentrena aquí -- solo forward pases en eval().
"""
import json
import os

import numpy as np
import torch

from .models import SetTransformer

_CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
EMBED_DIM = 128
_STAGE_CODES = [1, 2, 3, 4, 5]  # N3, N2, N1, REM, Wake


def load_channel_groups():
    with open(os.path.join(_CKPT_DIR, "channel_groups.json")) as f:
        return json.load(f)


def _load_config():
    with open(os.path.join(_CKPT_DIR, "config.json")) as f:
        return json.load(f)


def load_encoder(device):
    """Construye el SetTransformer con la arquitectura de config.json y carga
    best.pt (state_dict guardado desde un wrapper DataParallel -> prefijo
    "module." que hay que quitar para cargarlo en un modelo sin envolver,
    imprescindible para correr en CPU)."""
    config = _load_config()
    model = SetTransformer(
        config["in_channels"], config["patch_size"], config["embed_dim"],
        config["num_heads"], config["num_layers"],
        pooling_head=config["pooling_head"], dropout=0.0,
    )
    ckpt = torch.load(os.path.join(_CKPT_DIR, "best.pt"), map_location="cpu", weights_only=False)
    state_dict = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    samples_per_chunk = config["sampling_duration"] * 60 * config["sampling_freq"]
    return model, samples_per_chunk


@torch.no_grad()
def embed_bas_sequence(matrix, model, samples_per_chunk, device, chunk_batch=8):
    """
    matrix: np.ndarray (C, T) -- canales BAS ya resampleados/estandarizados
    (ver preprocessing.py). Devuelve np.ndarray (n_5s_windows, 128) con la
    secuencia de embeddings crudos por ventana (salida `embedding` del
    encoder, NO la pooled `x` -- es la que necesita el pooling por fase),
    o None si la grabación no llega ni a un bloque completo.

    chunk_batch: nº de bloques de 5min procesados juntos por forward pass
    (amortiza el overhead de Python/CPU del bucle sin cambiar ni un dato).
    """
    C, T = matrix.shape
    n_chunks = T // samples_per_chunk
    if n_chunks == 0:
        return None

    mask = torch.zeros(1, C, dtype=torch.bool, device=device)
    all_embs = []
    for start in range(0, n_chunks, chunk_batch):
        idxs = list(range(start, min(start + chunk_batch, n_chunks)))
        batch = np.stack([matrix[:, i * samples_per_chunk:(i + 1) * samples_per_chunk] for i in idxs])
        x = torch.from_numpy(batch).float().to(device)          # (B, C, samples_per_chunk)
        batch_mask = mask.expand(len(idxs), -1)
        _, embedding = model(x, batch_mask)                       # (B, S, 128)
        all_embs.append(embedding.cpu().numpy())
    return np.concatenate(all_embs, axis=0).reshape(-1, EMBED_DIM)  # (n_chunks*S, 128)


def stage_pool(seq, labels):
    """Mean-pool por cubo de fase CAISR (5 cubos x 128 = 640-dim). Idéntico a
    ablation.py::_stage_pool_np -- cubo vacío (fase ausente en el paciente) ->
    vector cero, señal informativa en sí misma."""
    n = min(seq.shape[0], len(labels))
    out = []
    for code in _STAGE_CODES:
        m = labels[:n] == code
        if m.any():
            out.append(seq[:n][m].mean(0))
        else:
            out.append(np.zeros(EMBED_DIM, dtype=np.float32))
    return np.concatenate(out)


def stats_pool(seq):
    """[mean,std,p25,p75] sobre toda la secuencia (512-dim) -- parameter-free,
    NO necesita anotaciones CAISR. Idéntico a ablation.py::_stats_pool_np,
    usado por pooling="stats" (K5_bas_no_demo, C1_bas_only, etc.)."""
    return np.concatenate([seq.mean(0), seq.std(0),
                            np.percentile(seq, 25, 0), np.percentile(seq, 75, 0)]).astype(np.float32)
