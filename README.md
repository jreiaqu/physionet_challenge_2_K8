# UPV Maths — George B. Moody PhysioNet Challenge 2026

Envío final del equipo **UPV Maths** al [George B. Moody PhysioNet Challenge 2026](https://physionetchallenges.org/2026/) (*Screening for Cognitive Impairment During Sleep Studies*): predicción de deterioro cognitivo futuro a partir de polisomnografías (PSG). Trabajo Fin de Grado en Matemáticas (UPV).

**Resultado:** AUC condicionada por edad de **0.635 en el test oculto**, puesto **19 de 42** equipos.

**Paper:** J. Reig-Aquino, N. Ortigosa. *Using a Frozen SleepFM Backbone to Predict Future Cognitive Impairment Through Polysomnography.* Computing in Cardiology 2026.

## Nuestro modelo

`team_code.py` porta `K8_bas_caisr_stage_both`, el modelo mas estable large<->small
del estudio de ablaciones sobre SleepFM del TFG (ver `MODEL_CONFIG` al principio del
fichero para el punto de configuracion): un encoder SetTransformer congelado
(vendorizado en `sleepfm_vendor/`, nunca se reentrena) que embebe la banda EEG (BAS)
por ventanas de 5s, pooling por fase de sueno CAISR (`sleepfm_vendor/encoder.py`),
mas demografia (edad/sexo) e indices clinicos derivados de CAISR
(`sleepfm_vendor/caisr_features.py`), alimentando un head MLP ligero que es lo unico
que `train_model` reentrena. Nunca lee `human_annotations/` (ausentes en
validation/test del reto).

Este repo es el envio K8. El envio K5 (`K5_bas_no_demo`, pooling estadistico
parameter-free, sin demografia ni CAISR) usa el mismo codigo y pipeline; la unica
diferencia es el bloque `MODEL_CONFIG` de `team_code.py`.

`train_model.py`, `run_model.py`, `helper_code.py`, `channel_table.csv` y el
`Dockerfile` son las versiones sin editar del repo de ejemplo oficial
([physionetchallenges/python-example-2026](https://github.com/physionetchallenges/python-example-2026)).

## Uso

```bash
pip install -r requirements.txt            # o: docker build -t image .
python train_model.py -d training_data -m model
python run_model.py   -d holdout_data -m model -o holdout_outputs
```

Los datos del Challenge (Human Sleep Project) no se incluyen en el repositorio; ver la [sección de datos](https://physionetchallenges.org/2026/#data) de la web del Challenge.

## Atribución

- **SleepFM** (`sleepfm_vendor/`): encoder preentrenado de [zou-group/sleepfm-clinical](https://github.com/zou-group/sleepfm-clinical) (Thapa et al., *Nature Medicine*, 2026). El código vendorizado está bajo licencia MIT; los pesos (`sleepfm_vendor/checkpoints/best.pt`) están bajo **CC BY-NC 4.0**, © Rahul Thapa, y no los cubre la licencia BSD-3 de este repositorio.
- **Código de ejemplo y evaluación**: [George B. Moody PhysioNet Challenges](https://physionetchallenges.org/2026/), BSD 3-Clause.
