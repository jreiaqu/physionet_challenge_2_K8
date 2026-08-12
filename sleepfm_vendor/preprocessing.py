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

Lectura con edfio, NO con mne (cambio tras diagnóstico en datos reales de
I0004, portado desde el repo hermano K5 tras confirmarse el mismo bug aquí):
mne.io.read_raw_edf asigna un único `info["sfreq"]` a TODO el fichero -- el
máximo de frecuencia nativa entre TODOS los canales, no solo los BAS --
calculado al abrir el fichero, antes de cualquier pick/drop. En ficheros con
canales ajenos a BAS a mayor frecuencia (visto en I0004: canales a 4Hz junto a
otros a 256/512Hz, con el BAS real a una frecuencia nativa distinta de ambos),
mne remuestrea el canal BAS a ese `sfreq` global (via scipy.signal.resample,
FFT) ANTES de que _resample_channel() lo toque, así que "orig_rate" quedaba
mal calculado y la señal ya venía alterada por un remuestreo no controlado.
Confirmado en 22 pacientes reales (I0002/I0006/S0001/I0007: 22/22 casos donde
el BAS coincidía con la frecuencia nativa real; I0004: 5/5 casos donde NO
coincidía). edfio no homogeneiza -- expone la frecuencia nativa real por canal
(`EdfSignal.sampling_frequency`), que es lo que necesita `_resample_channel`
como `orig_rate` para replicar el preprocesado offline correctamente.
"""
import numpy as np
from scipy.signal import butter, filtfilt

import edfio

from helper_code import load_rename_rules, standardize_channel_names_rename_only

RESAMPLE_RATE = 128  # frecuencia real de entrada del encoder (paper SleepFM: "resampling all
# signals to 128 Hz... segmented into 5-s windows [640 muestras], which serve as the model's
# fundamental input tokens... over a 5-min context window" -- coincide con config.json
# (sampling_freq=128, patch_size=640 -> 5s, samples_per_chunk=38400 -> 5min). Antes estaba a
# 256 (comentario que decia "igual que embed_large_in_batches.py"), lo cual desalineaba TODOS
# los patches/chunks temporales del encoder (cada "5s virtual" pasaba a ser 2.5s reales) para
# TODOS los pacientes de TODOS los sitios, no solo los que disparaban el bug de mne en I0004.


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
    Lee `edf_path` con edfio (lazy_load_data=True: cabecera al abrir, cada
    canal se trae de disco solo al acceder a `.data`, igual de perezoso que la
    versión anterior con mne). A diferencia de mne.io.read_raw_edf, edfio NO
    homogeneiza la frecuencia de muestreo entre canales -- cada EdfSignal
    conserva su `sampling_frequency` nativa real, imprescindible para que
    `_resample_channel` reciba el `orig_rate` correcto (ver nota del modulo:
    mne asignaba un sfreq global -- el maximo de TODO el fichero, no solo BAS --
    que en sitios como I0004 no coincidia con la frecuencia nativa real del
    BAS y lo remuestreaba de mas antes de que este codigo lo tocara).

    Si se da `rename_rules` (ver load_channel_rename_rules), primero estandariza
    los nombres de canal vía channel_table.csv (helper_code oficial) para
    capturar variantes de sitio que channel_groups.json no cubre. Luego se
    queda solo con los canales cuyo nombre estandarizado en minúsculas está en
    `bas_channels_lower` (channel_groups.json["BAS"], ver encoder.py), y
    resamplea/estandariza cada uno -- a su frecuencia nativa real -- a
    RESAMPLE_RATE Hz.

    Devuelve (channel_names: list[str], matrix: np.ndarray (C, T) float32) o
    (None, None) si no hay ningún canal BAS reconocible -- el caller debe
    tratarlo como "paciente sin señal BAS utilizable" (robustez de sitios
    ocultos con convenciones de canal distintas).
    """
    edf = edfio.read_edf(edf_path, lazy_load_data=True)
    orig_labels = list(edf.labels)

    rename_map, cols_to_drop = {}, set()
    if rename_rules:
        rename_map, drop_list = standardize_channel_names_rename_only(orig_labels, rename_rules)
        cols_to_drop = {c for c in drop_list if c in orig_labels}

    names, resampled = [], []
    seen = set()
    for sig in edf.signals:
        label = sig.label
        if label in cols_to_drop:
            continue
        std_name = rename_map.get(label, label)
        if std_name.lower() not in bas_channels_lower:
            continue
        name = std_name.lower()
        if name in seen:
            continue  # mismo criterio que _get_unique_name: nos quedamos con la 1a ocurrencia
        r = _resample_channel(sig.data, sig.sampling_frequency)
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
