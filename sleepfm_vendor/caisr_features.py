"""
caisr_features.py
==================
Vendorizado y reparametrizado desde src/sleepfm_clf/caisr_features.py del estudio
de ablaciones (TFG_Mates). Misma lógica exacta (codebook CAISR, índices clínicos,
pooling por fase) -- el único cambio es que aquí las funciones reciben la ruta del
fichero de anotaciones YA RESUELTA (vía `annotation_path`, construida en
team_code.py a partir de `data_folder`) en vez de construirla desde datasets
hardcodeados (`dataset_large_balanced`/`dataset_small`), porque en el reto el
data_folder lo da el organizador y cambia entre train/validation/test.

REGLA DURA (idéntica a la del estudio): estas funciones SOLO deben alimentarse de
`algorithmic_annotations` (CAISR), nunca de `human_annotations` -- ausentes en
validation/test del reto.

Usar SIEMPRE edfio, no mne.io.read_raw_edf: mne resamplea a una frecuencia común y
corrompe los canales de códigos discretos (fuerza todos los canales -de
frecuencias de muestreo distintas- a un único sfreq).

Codebook:
  arousal_caisr: 2 Hz,  {0,1}
  limb_caisr:    1 Hz,  {0,1,2}
  resp_caisr:    1 Hz,  {0..5} (0 = sin evento)
  stage_caisr:   1/30 Hz (época de 30s), {1=N3, 2=N2, 3=N1, 4=REM, 5=Wake, 9=relleno}
"""
import os
import numpy as np
import edfio

N_CLINICAL_FEATS = 10  # efficiency, waso_min, tst_min, pct_n1, pct_n2, pct_n3, pct_rem, arousal_idx, ahi, plmi


def _read_channels(path):
    """Devuelve dict canal->(np.ndarray, sfreq) o None si el fichero no existe."""
    if not os.path.exists(path):
        return None
    edf = edfio.read_edf(path)
    return {sig.label: (sig.data, sig.sampling_frequency) for sig in edf.signals}


def _events_per_hour(sig, sfreq):
    """Cuenta flancos de subida (0->>0) de un canal de eventos discretos."""
    if sig is None or len(sig) == 0:
        return 0.0
    binary = (sig > 0).astype(int)
    diff = np.diff(binary, prepend=0)
    n_events = np.count_nonzero(diff == 1)
    hours = len(sig) / sfreq / 3600.0
    return n_events / hours if hours > 0 else 0.0


def clinical_indices(annotation_path):
    """
    Devuelve np.ndarray(10,): [efficiency, waso_min, tst_min, pct_n1, pct_n2, pct_n3,
    pct_rem, arousal_idx, ahi, plmi]. Vector de ceros si falta el fichero (paciente
    sin anotación -- el modelo debe tolerarlo, igual que en test real).
    """
    chans = _read_channels(annotation_path)
    if chans is None:
        return np.zeros(N_CLINICAL_FEATS, dtype=np.float32)

    stage, _ = chans.get("stage_caisr", (np.array([]), 1.0))
    valid = stage[stage < 9.0]
    if len(valid) > 0:
        n_total = len(valid)
        n_sleep = np.count_nonzero(valid < 5)           # N1,N2,N3,REM (Wake=5)
        efficiency = n_sleep / n_total
        tst_min = n_sleep * 30.0 / 60.0
        pct_n1 = np.mean(valid == 3)
        pct_n2 = np.mean(valid == 2)
        pct_n3 = np.mean(valid == 1)
        pct_rem = np.mean(valid == 4)
        sleep_idx = np.where(valid < 5)[0]
        onset = sleep_idx[0] if len(sleep_idx) > 0 else 0
        waso_epochs = np.count_nonzero(valid[onset:] == 5)
        waso_min = waso_epochs * 30.0 / 60.0
    else:
        efficiency = tst_min = pct_n1 = pct_n2 = pct_n3 = pct_rem = waso_min = 0.0

    arousal_sig, arousal_sf = chans.get("arousal_caisr", (None, 1.0))
    resp_sig, resp_sf = chans.get("resp_caisr", (None, 1.0))
    limb_sig, limb_sf = chans.get("limb_caisr", (None, 1.0))
    arousal_idx = _events_per_hour(arousal_sig, arousal_sf)
    ahi = _events_per_hour(resp_sig, resp_sf)
    plmi = _events_per_hour(limb_sig, limb_sf)

    return np.array([efficiency, waso_min, tst_min, pct_n1, pct_n2, pct_n3, pct_rem,
                      arousal_idx, ahi, plmi], dtype=np.float32)


def stage_epochs(annotation_path):
    """np.ndarray de códigos de fase a resolución de época (30s), o None si falta el fichero."""
    chans = _read_channels(annotation_path)
    if chans is None:
        return None
    stage, _ = chans.get("stage_caisr", (np.array([]), 1.0))
    return stage


def window_stage_labels(stage_ep, n_windows, window_seconds=5.0):
    """
    Asigna a cada ventana de embedding (0..n_windows-1, de `window_seconds` cada una,
    empezando en t=0 de la grabación) el código de fase de la época de 30s en la que
    cae su punto medio. Devuelve np.ndarray(n_windows,) con códigos {1..5}; 0 = fase
    desconocida (fuera de rango / relleno 9 / fichero ausente).
    """
    out = np.zeros(n_windows, dtype=np.int64)
    if stage_ep is None or len(stage_ep) == 0:
        return out
    for w in range(n_windows):
        mid_t = (w + 0.5) * window_seconds
        ep_idx = int(mid_t // 30.0)
        if 0 <= ep_idx < len(stage_ep):
            code = stage_ep[ep_idx]
            out[w] = int(code) if code < 9.0 else 0
    return out
