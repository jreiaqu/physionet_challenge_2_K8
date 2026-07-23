"""
preprocessing.py
=================
Extracción de la matriz de canales BAS (banda EEG) a partir del EDF crudo de
polisomnografía, resampleada/estandarizada EXACTAMENTE igual que
data_processing/preprocessing_raw_data.py (EDFToHDF5Converter.read_edf +
resample_signals + safe_standardize) del estudio de ablaciones -- best.pt fue
entrenado sobre señal preprocesada con esa función, así que replicarla al byte
es lo que evita embeddings degenerados (norma casi-cero) en inferencia.

Diferencia respecto al pipeline offline del estudio: aquí NO se escribe un HDF5
intermedio en disco -- todo ocurre en memoria, por paciente, porque el reto no
tiene tiempo/espacio para un paso de conversión por lotes. El chunking en
bloques de `samples_per_chunk` (definido por el config.json del encoder, ver
sleepfm_vendor/encoder.py) es el mismo: el propio encoder fue entrenado leyendo
la señal resampleada en bloques de tamaño fijo, así que hay que trocear igual.

Solo se procesan canales BAS (los que aparecen en channel_groups.json bajo
"BAS") -- el modelo portado (K8_bas_caisr_stage_both) es BAS-only, así que no
hace falta cargar EKG/RESP/EMG (ahorra tiempo de lectura EDF, relevante en CPU).

Robustez de sitios ocultos (I0004/I0007, convenciones de canal distintas):
antes de matchear contra channel_groups.json se pasa por
helper_code.standardize_channel_names_rename_only usando channel_table.csv (el
del reto, sin editar) -- captura alias que channel_groups.json no cubre por sí
solo (p.ej. "F3:A2", "F3/M2", "EEG F3-A2", "ROC"/"LOC"), ya identificado en el
estudio como la causa de embeddings casi-cero -> AUROC 0.50 silencioso.
"""
import mne
import numpy as np
from scipy.signal import butter, filtfilt

from helper_code import load_rename_rules, standardize_channel_names_rename_only

RESAMPLE_RATE = 256  # igual que embed_large_in_batches.py / fix_and_embed_missing_large.py


def _safe_standardize(signal):
    mean = np.mean(signal)
    std = np.std(signal)
    if std == 0:
        return signal - mean
    return (signal - mean) / std


def _resample_channel(signal, orig_rate, target_rate=RESAMPLE_RATE):
    """Replica EDFToHDF5Converter.resample_signals para UN canal: filtro paso-bajo si
    se downsamplea, interpolación lineal, estandarización. Devuelve None si el
    resultado contiene NaN (mismo criterio de descarte que el pipeline offline)."""
    duration = len(signal) / orig_rate
    original_t = np.linspace(0, duration, num=len(signal), endpoint=False)
    new_n = int(duration * target_rate)
    new_t = np.linspace(0, duration, num=new_n, endpoint=False)

    if orig_rate > target_rate:
        nyquist = orig_rate / 2
        cutoff = min(target_rate / 2, nyquist)
        b, a = butter(4, cutoff / nyquist, btype="low", analog=False)
        signal = filtfilt(b, a, signal)

    resampled = np.interp(new_t, original_t, signal)
    standardized = _safe_standardize(resampled)
    if np.isnan(standardized).any():
        return None
    return standardized.astype(np.float32)


def load_channel_rename_rules(channel_table_csv):
    """Carga una vez (en team_code.py) las reglas de alias de channel_table.csv
    (del repo de ejemplo, sin editar) y las pasa a edf_to_bas_matrix por
    paciente -- evitar releer el CSV en cada llamada."""
    return load_rename_rules(channel_table_csv)


def edf_to_bas_matrix(edf_path, bas_channels_lower, rename_rules=None):
    """
    Lee `edf_path` con mne (igual que el pipeline offline -- NO edfio, que aquí
    resamplearía canales de EEG continuos sin problema, pero se mantiene mne por
    paridad exacta con el preprocesado usado para entrenar best.pt).

    Si se da `rename_rules` (ver load_channel_rename_rules), primero estandariza
    los nombres de canal vía channel_table.csv (helper_code oficial) para
    capturar variantes de sitio que channel_groups.json no cubre. Luego se
    queda solo con los canales cuyo nombre en minúsculas está en
    `bas_channels_lower` (channel_groups.json["BAS"], ver encoder.py), y
    resamplea/estandariza cada uno a RESAMPLE_RATE Hz.

    Devuelve (channel_names: list[str], matrix: np.ndarray (C, T) float32) o
    (None, None) si no hay ningún canal BAS reconocible -- el caller debe
    tratarlo como "paciente sin señal BAS utilizable" (robustez de sitios
    ocultos con convenciones de canal distintas).

    preload=False -- lee solo cabeceras al abrir el EDF; rename/drop/pick
    operan sobre metadatos (no requieren datos cargados) y get_data() más abajo
    solo entonces trae de disco los canales BAS ya filtrados. Con preload=True
    (versión anterior) se cargaban en RAM TODOS los canales del EDF (EEG+EOG+
    EMG+RESP+EKG+...) antes de descartar los que no son BAS -- verificado que
    esto no cambia ni un bit el resultado (mismo checksum/shape) pero reduce el
    pico de RAM ~35-50%+ según el sitio (más canales no-BAS en el montaje =
    más ahorro), relevante en sitios ocultos con montajes más grandes que los
    vistos en desarrollo.
    """
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")

    if rename_rules:
        rename_map, cols_to_drop = standardize_channel_names_rename_only(raw.ch_names, rename_rules)
        cols_to_drop = [c for c in cols_to_drop if c in raw.ch_names]
        if cols_to_drop:
            raw.drop_channels(cols_to_drop)
        rename_map = {k: v for k, v in rename_map.items() if k in raw.ch_names}
        if rename_map:
            raw.rename_channels(rename_map)

    keep = [ch for ch in raw.ch_names if ch.lower() in bas_channels_lower]
    if not keep:
        return None, None
    raw.pick(keep)

    signals = [raw.get_data(picks=[ch])[0] for ch in raw.ch_names]
    sfreq = raw.info["sfreq"]

    names, resampled = [], []
    seen = set()
    for ch, sig in zip(raw.ch_names, signals):
        name = ch.lower()
        if name in seen:
            continue  # mismo criterio que _get_unique_name: nos quedamos con la 1a ocurrencia
        r = _resample_channel(sig, sfreq)
        if r is None:
            continue
        seen.add(name)
        names.append(name)
        resampled.append(r)

    if not names:
        return None, None

    min_len = min(len(r) for r in resampled)
    matrix = np.stack([r[:min_len] for r in resampled])  # (C, T)
    return names, matrix
