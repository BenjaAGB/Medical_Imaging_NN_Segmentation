# Manual de programas
Todos usan `conda run --no-capture-output -n mi python ...` desde la raíz nueva. `--help` describe argumentos reales. Las rutas relativas se resuelven respecto al repositorio, sin rutas del servidor anterior.

## Entrenar exclusivamente con main.py
```bash
python main.py --config configs/train/unet5_25d.yaml --dry-run
python main.py --model unet5 --mode 2_5d --normalization multi_window --augmentation rotation --rotation-degrees 6 --rotation-probability 0.5 --loss bce_dice --sampling mixed --epochs 50 --batch-size 8 --lr 0.0003 --seed 43 --device cuda:0 --output outputs/runs/nuevo50
python main.py --config configs/train/pelvinext_a_2d.yaml --epochs 200 --device cuda:1 --output outputs/runs/A200
python main.py --config configs/train/pelvinext_c_3d.yaml --device cuda:1 --output outputs/runs/C3d
python main.py --resume outputs/runs/nuevo50/training_state.pth --epochs 100 --device cuda:0 --output outputs/runs/nuevo50
python main.py --preset baseline_unet5_25d --init-weights checkpoints/baseline/best.pth --epochs 50 --device cuda:0 --output outputs/runs/finetune_propio
```
Los ejemplos aquí muestran `python` abreviado; ejecútelos siempre mediante Conda mi. No se ejecutaron estos entrenamientos largos durante la migración. `--resume` recupera modelo,optimizador,scaler,RNG,muestreo e historial de estados schema2 del nuevo repositorio. Pesos históricos se cargan como init-weights en un directorio nuevo; no contienen estado de reanudación compatible por sí solos. best.pth/last.pth son state_dict; training_state.pth es estado completo, cargable solo desde fuentes confiables.

Modelos propios: unet5,pelvinext_a,pelvinext_c. Modalidades2d,2_5d,3d. Normalizaciones: multi_window,current_soft_window,wide_hu_window,nnunet_ct_style,own_ct_multiwindow; las dos últimas requieren estadísticas derivadas exclusivamente de train y proporcionadas en configuración o --stats-json. No se estima CTstats sobre validation/test. Augmentation:none,rotation,translation,scale con parámetros explícitos; imagen bilineal, máscara nearest y soporte válido sincronizados. En3D la rotación axial usa el mismo ángulo en todos los cortes. No se soportan flips implícitos de lateralidad. Pérdidas:bce,bce_dice,weighted_bce_dice; pesos calculados solo con train. Muestreo:natural,mixed,stratified; mixed requiere batch>=3 y negativos verificados. El motor actual admite AdamW, sin scheduler ni deep supervision; rechaza opciones no implementadas, no las ignora silenciosamente.

Salidas por run: config,model_config,dataset_fingerprint,env,history,train/validation,curvas,best.pth,last.pth,best.pt,training_state.pth,trazas deaugmentation/muestreo. El checkpoint se selecciona con joint_v1 cuando la validación es completa; una validación limitada de humo selecciona por pérdida y queda marcada diagnóstica. No se confunde con un estudio completo.

## Dataset / evaluación / rendimiento
```bash
python -m Dataset_Generation.inspect_dicom --source Data/Originales --output outputs/inventory.json
python -m Dataset_Generation.build_dataset --source Data/Originales --output Data/Procesados_nuevo --config configs/dataset_build.yaml
python -m Dataset_Generation.validate_dataset --root Data/Procesados_nuevo
python -m Evaluation.evaluate --preset baseline_unet5_25d --split val --device cuda:0 --output outputs/evaluation/nuevo
python -m Evaluation.compare_models --config configs/evaluate/compare_models.yaml --output outputs/comparacion --device cuda:0
python -m Evaluation.performance --checkpoint checkpoints/baseline/best.pth --device cuda:0 --output outputs/performance.json
```
Test requiere --protocol-json congelado con checkpoint_sha256 y thresholds antes de evaluar. El test interno ya estuvo expuesto históricamente y no es validación externa independiente. No se evaluó test durante la migración. Dice positivo y Dice válido se reportan separados, por órgano/paciente/slice con TP/FP/FN y negativos verificados; desconocidos quedan excluidos.

## Inferencia / RTSTRUCT / referencias publicadas
```bash
python -m Inference.infer_dicom --preset baseline_unet5_25d --dicom-dir Data/Originales/P003 --output outputs/predictions/nuevo --device cuda:0
python -m DICOM.export_rtstruct --prediction-dir outputs/predictions/nuevo --output outputs/RT.dcm --allow-partial
python -m DICOM.verify_rtstruct --rtstruct outputs/RT.dcm --dicom-dir Data/Originales/P003 --prediction-dir outputs/predictions/nuevo --output outputs/RT_verified.json
python -m Benchmarks.evaluate_pretrained --model cads --dicom-dir Data/Originales/P003 --output outputs/external/cads_nuevo/P003 --device cuda:1
python -m Benchmarks.evaluate_pretrained --model totalsegmentator --dicom-dir Data/Originales/P003 --output outputs/external/ts_nuevo/P003 --device cuda:3
python -m Benchmarks.compare_external --config configs/benchmarks/P003.yaml --output outputs/external/comparacion_nueva
```
Las GPU se comprueban antes de ejecutar: memoria y ausencia de procesos ajenos en esa GPU; no se detiene ni desalojan procesos. Un servidor compartido aún necesita coordinación del usuario para evitar carreras entre la comprobación y el inicio.

## Figuras y reconstrucción
```bash
python -m Inference.reconstruct --prediction-dir outputs/predictions/nuevo --output outputs/reconstruction.json
python -m Evaluation.evaluate_volume --prediction-dir outputs/predictions/nuevo --patient P003 --output outputs/volume_metrics
python -m Evaluation.visualize_prediction --prediction-dir outputs/predictions/nuevo --dicom-dir Data/Originales/P003 --gt-patient P003 --slice 30 --output outputs/figures/P003_30_nueva
```
Omitir --gt-patient genera una figura de predicción sin cargar GT. La evaluación volumétrica cubre todos los planos inferidos con GT verificada; su dominio difiere del índice de centrales positivas y no se deben comparar esos Dice directamente. Las figuras no alteran métricas y se guardan como PNG300dpi y SVG.

## Ubicación independiente después del traslado

Esta entrega se encuentra en la carpeta `nn_segmentation_ct` directamente bajo Desktop, fuera del proyecto histórico. Abra una terminal en Desktop y ejecute:

```bash
cd nn_segmentation_ct
conda run --no-capture-output -n mi python main.py --help
conda run --no-capture-output -n mi python main.py --config configs/baseline_unet5_25d.yaml --dry-run
conda run --no-capture-output -n mi python -m pytest -q tests
conda run --no-capture-output -n mi python -m scripts.check_github_safety
```

Los resultados privados del traslado y los dos entrenamientos reales acotados están en `reports/desktop_migration_20261202/`. Las rutas internas siguen siendo relativas; ningún programa necesita el proyecto histórico. Consulte docs/licenses_and_attribution.md antes de publicar.
