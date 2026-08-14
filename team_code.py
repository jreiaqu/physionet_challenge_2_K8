#!/usr/bin/env python

# Edit this script to add your team's code. Some functions are *required*, but you can edit most parts of the required functions,
# change or remove non-required functions, and add your own functions.

################################################################################
#
# SleepFM (encoder congelado) + head ligero, parametrizado por MODEL_CONFIG.
# Puerto del estudio de ablaciones sobre SleepFM (TFG_Mates/src/sleepfm_clf) --
# ver TFG_Mates/results/ablation_report_large_full.md para el detalle de cada
# exp_id (best_params de Optuna, arquitectura). MODEL_CONFIG es el UNICO punto
# a tocar para cambiar de fila del estudio (K5, K8, L3b, K1...) sin tocar el
# resto del pipeline -- las dimensiones de entrada (BAS_POOLED_DIM/DEMO_DIM/
# CAISR_DIM/IN_DIM) y el uso o no de anotaciones CAISR (_NEEDS_STAGE) se
# derivan automaticamente de `pooling`/`demo_level`/`caisr`.
#
################################################################################

import copy
import multiprocessing as mp
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from helper_code import *
from sleepfm_vendor.caisr_features import clinical_indices, stage_epochs, window_stage_labels
from sleepfm_vendor.encoder import embed_bas_sequence, load_channel_groups, load_encoder, stage_pool, stats_pool
from sleepfm_vendor.metrics import age_conditioned_auroc, find_threshold_youden
from sleepfm_vendor.preprocessing import edf_to_bas_matrix, load_channel_rename_rules

# channel_table.csv vive en la raíz del repo (del ejemplo oficial, sin editar) --
# se reusa para la robustez de nombres de canal en sitios ocultos, ver preprocessing.py.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHANNEL_TABLE_PATH = os.path.join(_SCRIPT_DIR, "channel_table.csv")

# Cache de demographics.csv por ruta -- helper_code.load_diagnoses()/load_demographics()
# (oficiales, sin editar) hacen un pd.read_csv() COMPLETO en cada llamada, y se llaman
# UNA VEZ POR PACIENTE (train_model: label+demo; run_model: demo, K8 usa demo_level="age_sex").
# Con N pacientes eso es O(N) relecturas completas de un CSV de O(N) filas -> O(N^2),
# riesgo real de timeout en un hidden set grande. _cached_label/_cached_demographics
# replican exactamente la misma logica de filtrado (mismo mask, mismas excepciones,
# mismo parseo) pero sobre un DataFrame cacheado en memoria en vez de releer el fichero.
_demographics_cache = {}


def _demographics_df(demographics_path):
    df = _demographics_cache.get(demographics_path)
    if df is None:
        df = pd.read_csv(demographics_path)
        _demographics_cache[demographics_path] = df
    return df


def _cached_label(demographics_path, patient_id):
    """Misma logica que helper_code.load_diagnoses(), sobre el DataFrame cacheado."""
    df = _demographics_df(demographics_path)
    mask = df[HEADERS["bids_folder"]] == patient_id
    if mask.sum() == 0:
        raise ValueError(f"Patient ID {patient_id} not found in {demographics_path}.")
    val = df.loc[mask, HEADERS["label"]].values[0]
    if pd.isna(val):
        raise ValueError(f"Cognitive Impairment diagnosis is missing for patient {patient_id}.")
    if isinstance(val, str):
        return 1 if str(val).casefold() == "true" else 0
    return 1 if val else 0


def _cached_demographics(demographics_path, patient_id, session_id):
    """Misma logica que helper_code.load_demographics(), sobre el DataFrame cacheado."""
    df = _demographics_df(demographics_path)
    mask = (df[HEADERS["bids_folder"]] == patient_id) & (df[HEADERS["session_id"]] == session_id)
    patient_data = df.loc[mask]
    if not patient_data.empty:
        return patient_data.iloc[0].to_dict()
    return {}

################################################################################
# Configuracion del modelo portado — UNICO punto a tocar para cambiar de fila
# del ablation study (K5, K8, L3b, K1...) sin tocar el resto del pipeline.
# `pooling`/`demo_level`/`caisr` siguen exactamente la semantica de config en
# src/sleepfm_clf/models/ablation.py -- ver results/ablation_report_large_full.md
# para el detalle de cada exp_id (best_params de Optuna, 40 trials, re-tuneados
# sobre dataset_large COMPLETO -- no el balanceado -- prevalencia natural ~8%,
# mas representativo del reto que la corrida anterior).
#
# DOS ENVIOS = DOS REPOS SEPARADOS (decision explicita: no fiarse de que
# "commit nuevo despues de enviar el formulario" no pise el envio anterior --
# el formulario del reto solo pide una URL, sin hash de commit, así que hay
# ambiguedad real sobre CUANDO clonan). Este repo es el envio K8
# (K8_bas_caisr_stage_both). El envio K5 (K5_bas_no_demo) vive en el repo
# hermano TFG_Mates/Reto/physionet_challenge_1_K5/ -- mismo codigo/pipeline, unica
# diferencia es este bloque MODEL_CONFIG.
################################################################################

MODEL_CONFIG = dict(
    exp_id="K8_bas_caisr_stage_both",
    pooling="caisr_stage",     # "stats" | "caisr_stage"
    demo_level="age_sex",       # "none" | "age_sex"
    caisr={"mode": "both", "source": "caisr"},   # None | {"mode": "clinical_indices"|"pool_by_stage"|"both", "source": "caisr"}
    hidden_dims=[220, 104, 952],
    dropout=0.32868384391870376,
    lr=0.01096034115151459,
    weight_decay=0.0007250738345288655,
    batch_size=16,
)

_POOLED_DIM = {"stats": 512, "caisr_stage": 640}   # ver _PER_MOD_DIMS en ablation.py
BAS_POOLED_DIM = _POOLED_DIM[MODEL_CONFIG["pooling"]]
DEMO_DIM = {"none": 0, "age_sex": 2}[MODEL_CONFIG["demo_level"]]
_caisr_cfg = MODEL_CONFIG.get("caisr")
CAISR_DIM = 10 if (_caisr_cfg and _caisr_cfg.get("mode") in ("clinical_indices", "both")) else 0
_NEEDS_STAGE = MODEL_CONFIG["pooling"] == "caisr_stage" or (_caisr_cfg and _caisr_cfg.get("mode") in ("pool_by_stage", "both"))
IN_DIM = BAS_POOLED_DIM + DEMO_DIM + CAISR_DIM

# Protocolo de entrenamiento del head, identico a src/sleepfm_clf/models/ablation.py
# (Fase overnight, n_trials=40 -- ver report.md "Cambio de protocolo — ampliacion de busqueda").
_WARMUP, _PATIENCE, _ROLL = 10, 25, 3
_MAX_EPOCHS = 90
_INTERNAL_VAL_FRAC = 0.15   # split SOLO para early-stopping/umbral -- ver train_model()
_SEED = 42

MODEL_FILENAME = "model.joblib"

# Nº de procesos worker para la extraccion paralela de features en la rama CPU
# de train_model (ver _extract_worker). Deja 1 core libre para el proceso
# principal/orquestacion; nunca menos de 1.
_N_EXTRACT_WORKERS = max(1, (os.cpu_count() or 1) - 1)


################################################################################
#
# Extraccion paralela de features (solo rama CPU de train_model) -- ver nota en
# train_model(). En GPU un solo proceso ya satura el encoder, así que esa rama
# sigue 100% secuencial (sin tocar, ya validada); en CPU, con 96h de limite y
# datasets de miles de pacientes, un bucle serial deja 15/16 vCPUs ociosos todo
# el tiempo -- motivo real de un timeout de entrenamiento ya observado sin GPU.
#
################################################################################

def _init_extract_worker(bas_channels_lower, rename_rules):
    """Inicializador de cada proceso worker del Pool: carga el encoder SleepFM
    UNA VEZ POR PROCESO (no una vez por paciente) y fija torch a 1 hilo -- si
    cada uno de los N workers usara todos los cores para BLAS a la vez se
    pisarian entre si (oversubscription) y se perderia el paralelismo que se
    busca al repartir pacientes entre procesos."""
    global _worker_encoder, _worker_samples_per_chunk, _worker_bas_channels_lower, _worker_rename_rules
    torch.set_num_threads(1)
    _worker_encoder, _worker_samples_per_chunk = load_encoder(torch.device("cpu"))
    _worker_bas_channels_lower = bas_channels_lower
    _worker_rename_rules = rename_rules


def _extract_worker(task):
    """Un paciente, ejecutado dentro de un proceso worker del Pool. Nunca
    lanza -- una excepcion de un paciente concreto no debe tumbar el Pool
    entero -- devuelve ("ok", (bas_pooled, caisr, label, age, sex)) o
    ("skip", motivo), mismo criterio de descarte que la rama secuencial."""
    data_folder, site_id, patient_id, session_id, demographics_path = task
    try:
        feats = _extract_features(data_folder, site_id, patient_id, session_id,
                                   _worker_encoder, _worker_samples_per_chunk,
                                   _worker_bas_channels_lower, torch.device("cpu"),
                                   _worker_rename_rules)
        if feats is None:
            return patient_id, "skip", "sin EDF/BAS reconocible"
        bas_pooled, caisr = feats
        label = _cached_label(demographics_path, patient_id)
        demo = _cached_demographics(demographics_path, patient_id, session_id)
        age = load_age(demo)
        age = 0.0 if np.isnan(age) else age
        sex = 1.0 if load_sex(demo) == "Female" else 0.0
        return patient_id, "ok", (bas_pooled, caisr, float(label), age, sex)
    except Exception as e:
        return patient_id, "skip", str(e)


################################################################################
#
# Required functions. Edit these functions to add your code, but do not change the arguments for the functions.
#
################################################################################

def train_model(data_folder, model_folder, verbose):
    """
    Regla Dura 4 del reto: este train_model se re-ejecuta con el data_folder que
    de el organizador (su propio training set, con prevalencia/tamano propios) —
    el encoder SleepFM esta SIEMPRE congelado (nunca se entrena, vendorizado en
    sleepfm_vendor/checkpoints/best.pt); lo unico que aprende de `data_folder`
    es el head ligero (MLP sobre BAS pooled + demo + indices clinicos CAISR).

    Split interno 85/15 (semilla fija): el reto no da un data_folder de
    validacion separado para train_model, asi que reservamos un 15% del propio
    data_folder SOLO para early-stopping (misma logica warmup/patience/roll que
    ablation.py::train_fold) y para calcular el umbral de Youden. El head
    final que se guarda es el entrenado sobre el 85% restante (no se reentrena
    sobre el 100% tras el early-stopping) -- decision deliberada para mantener
    el pipeline simple y de bajo riesgo; con mas tiempo se podria reentrenar
    sobre el 100% con el nº de epochs encontrado en el split interno.

    Extraccion de features: en GPU, secuencial (un proceso ya satura el
    encoder). En CPU, en paralelo con un Pool de _N_EXTRACT_WORKERS procesos
    (ver _extract_worker) -- con datasets de miles de pacientes y el limite de
    96h del reto, un bucle serial deja la mayoria de los vCPUs disponibles
    ociosos (timeout de entrenamiento ya observado sin GPU en un dataset de
    ~6000 pacientes). Se usa Pool.imap (NO imap_unordered) para conservar el
    mismo orden que produce find_patients() -- el split interno 85/15 de mas
    abajo depende de ese orden para ser reproducible con _SEED fija.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if verbose:
        print("Finding the Challenge data...")

    demographics_path = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patient_metadata_list = find_patients(demographics_path)
    if len(patient_metadata_list) == 0:
        raise FileNotFoundError("No data were provided.")

    channel_groups = load_channel_groups()
    bas_channels_lower = {c.lower() for c in channel_groups["BAS"]}
    rename_rules = load_channel_rename_rules(CHANNEL_TABLE_PATH)

    X_bas, X_demo, X_caisr, y_list, ages = [], [], [], [], []
    n_skipped = 0

    if device.type == "cuda":
        # Un solo proceso ya satura la GPU -- camino secuencial original, sin
        # tocar (ya validado en un envio real con GPU).
        encoder, samples_per_chunk = load_encoder(device)
        if verbose:
            print(f"Encoder SleepFM cargado en {device}. Extrayendo features de {len(patient_metadata_list)} pacientes...")

        pbar = tqdm(patient_metadata_list, disable=not verbose, desc="Extrayendo features")
        for record in pbar:
            patient_id = record[HEADERS["bids_folder"]]
            site_id = record[HEADERS["site_id"]]
            session_id = record[HEADERS["session_id"]]
            try:
                feats = _extract_features(data_folder, site_id, patient_id, session_id,
                                           encoder, samples_per_chunk, bas_channels_lower, device, rename_rules)
                if feats is None:
                    n_skipped += 1
                    continue
                bas_pooled, caisr = feats
                label = _cached_label(demographics_path, patient_id)
                demo = _cached_demographics(demographics_path, patient_id, session_id)
                age = load_age(demo)
                age = 0.0 if np.isnan(age) else age
                sex = 1.0 if load_sex(demo) == "Female" else 0.0
            except Exception as e:
                n_skipped += 1
                if verbose:
                    tqdm.write(f"  Skip {patient_id}: {e}")
                continue

            X_bas.append(bas_pooled)
            X_demo.append([age, sex] if DEMO_DIM > 0 else [])
            X_caisr.append(caisr)
            y_list.append(float(label))
            ages.append(age)
    else:
        # Sin GPU: reparte la extraccion entre _N_EXTRACT_WORKERS procesos
        # (ver nota en el docstring de train_model). _demographics_df() se
        # ceba aqui en el proceso principal para que, con fork (Linux, el
        # arranque por defecto de multiprocessing y el que usa el Docker del
        # reto), los workers hijos hereden el cache ya calentado en vez de
        # releer el CSV cada uno por su cuenta.
        _demographics_df(demographics_path)
        if verbose:
            print(f"Sin GPU: extrayendo features de {len(patient_metadata_list)} pacientes "
                  f"con {_N_EXTRACT_WORKERS} procesos en paralelo...")

        tasks = [
            (data_folder, r[HEADERS["site_id"]], r[HEADERS["bids_folder"]], r[HEADERS["session_id"]], demographics_path)
            for r in patient_metadata_list
        ]
        with mp.Pool(processes=_N_EXTRACT_WORKERS, initializer=_init_extract_worker,
                     initargs=(bas_channels_lower, rename_rules)) as pool:
            results = tqdm(pool.imap(_extract_worker, tasks, chunksize=1),
                            total=len(tasks), disable=not verbose, desc="Extrayendo features")
            for patient_id, status, payload in results:
                if status == "skip":
                    n_skipped += 1
                    if verbose:
                        tqdm.write(f"  Skip {patient_id}: {payload}")
                    continue
                bas_pooled, caisr, label, age, sex = payload
                X_bas.append(bas_pooled)
                X_demo.append([age, sex] if DEMO_DIM > 0 else [])
                X_caisr.append(caisr)
                y_list.append(label)
                ages.append(age)

    if verbose:
        why = "sin EDF/BAS reconocible" + (" o sin anotaciones CAISR utilizables" if _NEEDS_STAGE else "")
        print(f"Pacientes usables: {len(y_list)} / {len(patient_metadata_list)} ({n_skipped} descartados: {why}).")

    os.makedirs(model_folder, exist_ok=True)

    if len(y_list) < 10 or len(set(y_list)) < 2:
        # Dataset degenerado (smoke test minusculo, o una sola clase presente):
        # no hay con que entrenar un head fiable. Guardamos SOLO el prior --
        # run_model caera siempre al fallback de prior (mejor que un modelo
        # con pesos aleatorios prediciendo con falsa confianza).
        prior = float(np.mean(y_list)) if len(y_list) else 0.5
        joblib.dump({"prior_only": True, "prior": prior, "threshold": 0.5},
                     os.path.join(model_folder, MODEL_FILENAME))
        if verbose:
            print(f"Dataset insuficiente para entrenar el head -- modelo prior-only (prior={prior:.4f}).")
        return

    X_bas = np.stack(X_bas).astype(np.float32)
    X_demo = np.array(X_demo, dtype=np.float32)
    X_caisr = np.stack(X_caisr).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    ages = np.array(ages, dtype=np.float32)

    stratify = y if len(set(y_list)) > 1 and min(np.bincount(y.astype(int))) >= 2 else None
    tr_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=_INTERNAL_VAL_FRAC, random_state=_SEED, stratify=stratify)

    bas_scaler = StandardScaler().fit(X_bas[tr_idx])
    demo_scaler = StandardScaler().fit(X_demo[tr_idx]) if DEMO_DIM > 0 else None
    caisr_scaler = StandardScaler().fit(X_caisr[tr_idx]) if CAISR_DIM > 0 else None

    def _scale(scaler, arr, idx):
        return scaler.transform(arr[idx]) if scaler is not None else arr[idx]

    def build_X(idx):
        return np.concatenate([
            bas_scaler.transform(X_bas[idx]),
            _scale(demo_scaler, X_demo, idx),
            _scale(caisr_scaler, X_caisr, idx),
        ], axis=1).astype(np.float32)

    X_tr, X_val = build_X(tr_idx), build_X(val_idx)
    y_tr, y_val = y[tr_idx], y[val_idx]
    ages_val = ages[val_idx]

    if verbose:
        print(f"Entrenando head ({len(tr_idx)} train / {len(val_idx)} val interno para early-stopping)...")

    best_state, best_probs = _train_head(X_tr, y_tr, X_val, y_val, ages_val, device, verbose)
    threshold = find_threshold_youden(y_val, best_probs)
    prior = float(y_tr.mean())

    def _scaler_arrays(scaler, dim):
        if scaler is None:
            return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
        return scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)

    demo_mean, demo_scale = _scaler_arrays(demo_scaler, DEMO_DIM)
    caisr_mean, caisr_scale = _scaler_arrays(caisr_scaler, CAISR_DIM)

    payload = {
        "prior_only": False,
        # .cpu() explícito: si train_model corre en una máquina con GPU visible,
        # best_state queda con tensores CUDA -- joblib los serializaría tal cual, y
        # load_model() (sin try/except, a diferencia del bucle por paciente de
        # run_model) crashearía con RuntimeError al deserializar en un entorno de
        # Inference sin GPU disponible, tumbando TODO el proceso antes de predecir
        # un solo paciente. Guardar siempre en CPU es portable en ambas direcciones
        # (head.to(device) en load_model ya reubica al device que haya disponible).
        "head_state_dict": {k: v.cpu() for k, v in best_state.items()},
        "in_dim": IN_DIM,
        "hidden_dims": MODEL_CONFIG["hidden_dims"],
        "dropout": MODEL_CONFIG["dropout"],
        "bas_scaler_mean": bas_scaler.mean_.astype(np.float32),
        "bas_scaler_scale": bas_scaler.scale_.astype(np.float32),
        "demo_scaler_mean": demo_mean,
        "demo_scaler_scale": demo_scale,
        "caisr_scaler_mean": caisr_mean,
        "caisr_scaler_scale": caisr_scale,
        "threshold": threshold,
        "prior": prior,
    }
    joblib.dump(payload, os.path.join(model_folder, MODEL_FILENAME))

    if verbose:
        val_auc = age_conditioned_auroc(y_val, best_probs, ages_val)
        print(f"Entrenamiento completo. threshold_youden={threshold:.4f} prior={prior:.4f} "
              f"val_age_cond_auroc={val_auc:.4f}")
        print("Done.")


def load_model(model_folder, verbose):
    """Carga el head + scalers producidos por train_model, y referencia el
    encoder SleepFM vendorizado (best.pt) -- SIEMPRE congelado, NUNCA se guarda
    ni se recarga desde model_folder.

    run_model.py llama a esta función UNA vez, sin try/except alrededor (a
    diferencia del bucle por paciente de run_model(), que sí está protegido) --
    cualquier excepcion aqui tumba TODA la inferencia antes de predecir un solo
    paciente. Por eso todo el cuerpo (salvo el propio joblib.load) esta dentro
    de un try/except: ante cualquier fallo inesperado (encoder corrupto,
    mismatch de arquitectura, etc.) se degrada a un modelo prior-only en vez de
    crashear el proceso entero -- mismo patron de robustez que run_model()."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = joblib.load(os.path.join(model_folder, MODEL_FILENAME))

    if payload.get("prior_only"):
        return {"prior_only": True, "prior": payload["prior"], "threshold": payload.get("threshold", 0.5)}

    try:
        encoder, samples_per_chunk = load_encoder(device)
        channel_groups = load_channel_groups()
        bas_channels_lower = {c.lower() for c in channel_groups["BAS"]}
        rename_rules = load_channel_rename_rules(CHANNEL_TABLE_PATH)

        head = build_head(payload["in_dim"], payload["hidden_dims"], payload["dropout"])
        head.load_state_dict(payload["head_state_dict"])
        head.to(device)
        head.eval()
    except Exception as e:
        if verbose:
            print(f"load_model: fallo reconstruyendo encoder/head ({e}) -- degradando a prior-only.")
        return {"prior_only": True, "prior": payload.get("prior", 0.5), "threshold": payload.get("threshold", 0.5)}

    return {
        "prior_only": False,
        "head": head,
        "device": device,
        "encoder": encoder,
        "samples_per_chunk": samples_per_chunk,
        "bas_channels_lower": bas_channels_lower,
        "rename_rules": rename_rules,
        "bas_scaler_mean": payload["bas_scaler_mean"], "bas_scaler_scale": payload["bas_scaler_scale"],
        "demo_scaler_mean": payload["demo_scaler_mean"], "demo_scaler_scale": payload["demo_scaler_scale"],
        "caisr_scaler_mean": payload["caisr_scaler_mean"], "caisr_scaler_scale": payload["caisr_scaler_scale"],
        "threshold": payload["threshold"],
        "prior": payload["prior"],
    }


def run_model(model, record, data_folder, verbose):
    """
    Pipeline EDF -> BAS matrix -> embeddings SleepFM -> pooling por fase CAISR
    -> head, para UN paciente. NUNCA lee human_annotations (Regla Dura 3).

    Ante cualquier fallo (EDF ilegible, sin canales BAS reconocibles, sin
    anotaciones CAISR utilizables, etc.) cae al prior de prevalencia aprendido
    en train_model en vez de un 0.5 fijo o un NaN -- mas informativo en los
    stress-tests del reto (prevalencia distinta) y evita fallos silenciosos.
    """
    prior = float(model.get("prior", 0.5))
    threshold_prior = float(model.get("threshold", 0.5))

    if model.get("prior_only"):
        return bool(prior >= threshold_prior), prior

    try:
        patient_id = record[HEADERS["bids_folder"]]
        site_id = record[HEADERS["site_id"]]
        session_id = record[HEADERS["session_id"]]

        feats = _extract_features(data_folder, site_id, patient_id, session_id,
                                   model["encoder"], model["samples_per_chunk"],
                                   model["bas_channels_lower"], model["device"], model["rename_rules"])
        if feats is None:
            if verbose:
                print(f"Sin features utilizables para {patient_id} -- fallback a prior.")
            return bool(prior >= threshold_prior), prior

        bas_pooled, caisr = feats
        demo_raw = np.zeros(0, dtype=np.float32)
        if DEMO_DIM > 0:
            demographics_path = os.path.join(data_folder, DEMOGRAPHICS_FILE)
            demo = _cached_demographics(demographics_path, patient_id, session_id)
            age = load_age(demo)
            age = 0.0 if np.isnan(age) else age
            sex = 1.0 if load_sex(demo) == "Female" else 0.0
            demo_raw = np.array([age, sex], dtype=np.float32)

        bas_s = (bas_pooled - model["bas_scaler_mean"]) / model["bas_scaler_scale"]
        demo_s = (demo_raw - model["demo_scaler_mean"]) / model["demo_scaler_scale"]
        caisr_s = (caisr - model["caisr_scaler_mean"]) / model["caisr_scaler_scale"]
        x = np.concatenate([bas_s, demo_s, caisr_s]).astype(np.float32)
        x_t = torch.tensor(x, dtype=torch.float32, device=model["device"]).unsqueeze(0)

        model["head"].eval()
        with torch.no_grad():
            probability_output = torch.sigmoid(model["head"](x_t)).item()
        if not np.isfinite(probability_output):
            # NaN/Inf no dispara ninguna excepcion (float('nan') es "valido" para
            # is_number/is_boolean de helper_code.py, y NaN >= threshold es SIEMPRE
            # False en Python) -- sin este chequeo, un NaN se cuela silenciosamente
            # como una prediccion "valida" (False, nan) en vez de caer al prior.
            # Se fuerza aqui para que el except de abajo lo capture igual que
            # cualquier otro fallo de extraccion/inferencia.
            raise ValueError(f"probability_output no finito: {probability_output}")
        binary_output = bool(probability_output >= model["threshold"])
        return binary_output, float(probability_output)

    except Exception as e:
        if verbose:
            print(f"Unexpected inference error for {record.get(HEADERS['bids_folder'], 'Unknown')}: {e} -- fallback a prior.")
        return bool(prior >= threshold_prior), prior


################################################################################
#
# Optional functions. You can change or remove these functions and/or add new functions.
#
################################################################################

def build_head(in_dim, hidden_dims, dropout):
    """Cabeza MLP -- misma arquitectura que AblationNet.head (ablation.py),
    solo la parte de la red que combina el vector pooled (BAS + demo + caisr);
    el pooling/escalado ya viene resuelto en el vector de entrada."""
    layers, prev = [], in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def _extract_features(data_folder, site_id, patient_id, session_id, encoder, samples_per_chunk,
                       bas_channels_lower, device, rename_rules=None):
    """Devuelve (bas_pooled: np.ndarray(BAS_POOLED_DIM,), caisr: np.ndarray(CAISR_DIM,))
    o None si el paciente no tiene señal BAS reconocible, o (solo si la config
    activa en MODEL_CONFIG necesita fase CAISR, ver _NEEDS_STAGE) no tiene
    anotaciones CAISR utilizables (fase por ventana totalmente desconocida ->
    pooling degenerado a ceros, se trata igual que un fallo de extracción en
    vez de dejarlo pasar). Configs con pooling="stats" y sin `caisr` (p.ej.
    K5_bas_no_demo) NUNCA tocan algorithmic_annotations/ -- un punto de fallo
    menos."""
    edf_path = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, site_id,
                             f"{patient_id}_ses-{session_id}.edf")
    annot_path = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id,
                               f"{patient_id}_ses-{session_id}_caisr_annotations.edf")
    if not os.path.exists(edf_path):
        return None

    _, matrix = edf_to_bas_matrix(edf_path, bas_channels_lower, rename_rules)
    if matrix is None:
        return None

    embed_seq = embed_bas_sequence(matrix, encoder, samples_per_chunk, device)
    if embed_seq is None:
        return None

    stage_labels = None
    if _NEEDS_STAGE:
        stage_ep = stage_epochs(annot_path)
        if stage_ep is None:
            return None
        stage_labels = window_stage_labels(stage_ep, embed_seq.shape[0], window_seconds=5.0)
        if not np.any((stage_labels >= 1) & (stage_labels <= 5)):
            return None  # ninguna ventana con fase conocida -> pooling seria todo-ceros

    if MODEL_CONFIG["pooling"] == "caisr_stage":
        bas_pooled = stage_pool(embed_seq, stage_labels)
    else:
        bas_pooled = stats_pool(embed_seq)

    caisr = clinical_indices(annot_path) if CAISR_DIM > 0 else np.zeros(0, dtype=np.float32)
    return bas_pooled, caisr


def _train_head(X_tr, y_tr, X_val, y_val, ages_val, device, verbose):
    """Entrena build_head() con los best_params de Optuna de MODEL_CONFIG,
    protocolo identico a ablation.py::train_fold (rama de pooling precomputado):
    Adam + CosineAnnealingLR, BCE con pos_weight, early-stopping sobre la media
    movil-3 de age_conditioned_auroc (warmup=10, patience=25, max_epochs=90).
    Devuelve (best_state_dict, best_val_probs)."""
    # _SEED fija train_test_split (arriba, en train_model) pero NO el RNG global
    # de torch -- sin esto, la inicializacion de build_head(), el shuffling de
    # iterate_batches() (torch.randperm) y el dropout salen de una semilla no
    # controlada (entropia del SO al arrancar el proceso), y dos llamadas a
    # train_model() con el MISMO data_folder producen cabezas y probabilidades
    # distintas -- confirmado empiricamente: dos entrenamientos identicos dieron
    # p.ej. 0.35 y 0.05 para el mismo paciente.
    torch.manual_seed(_SEED)
    model = build_head(IN_DIM, MODEL_CONFIG["hidden_dims"], MODEL_CONFIG["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=MODEL_CONFIG["lr"], weight_decay=MODEL_CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=_MAX_EPOCHS, eta_min=1e-6)

    n_pos = max((y_tr == 1).sum(), 1)
    n_neg = (y_tr == 0).sum()
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    batch_size = min(MODEL_CONFIG["batch_size"], len(y_tr))
    n_tr = len(y_tr)

    def iterate_batches():
        perm = torch.randperm(n_tr, device=device)
        n_full = (n_tr // batch_size) * batch_size
        for s in range(0, n_full, batch_size):
            yield perm[s:s + batch_size]
        rem = n_tr - n_full
        if rem >= 2:
            yield perm[n_full:]

    auc_history, best_roll, best_state, best_probs, no_improve = [], -1.0, None, None, 0
    pbar = tqdm(range(_MAX_EPOCHS), disable=not verbose, desc="  epoch", leave=False)
    for epoch in pbar:
        model.train()
        for idx in iterate_batches():
            optimizer.zero_grad()
            logits = model(X_tr_t[idx]).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y_tr_t[idx], pos_weight=pos_weight)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t).squeeze(-1)).cpu().numpy()

        auc = age_conditioned_auroc(y_val, val_probs, ages_val)
        if np.isnan(auc):
            auc = roc_auc_score(y_val, val_probs) if len(set(y_val.tolist())) > 1 else 0.5
        auc_history.append(auc)

        if (epoch + 1) >= _WARMUP and len(auc_history) >= _ROLL:
            roll = float(np.mean(auc_history[-_ROLL:]))
            if roll > best_roll:
                best_roll = roll
                best_state = copy.deepcopy(model.state_dict())
                best_probs = val_probs.copy()
                no_improve = 0
            else:
                no_improve += 1
            if verbose:
                pbar.set_postfix(roll3=f"{roll:.4f}", pat=f"{no_improve}/{_PATIENCE}")
            if no_improve >= _PATIENCE:
                break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        model.eval()
        with torch.no_grad():
            best_probs = torch.sigmoid(model(X_val_t).squeeze(-1)).cpu().numpy()

    return best_state, best_probs
