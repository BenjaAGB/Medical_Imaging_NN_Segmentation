# Mapa de migración, previo a la copia

| Origen | Destino | Función | Prueba |
|---|---|---|---|
| Training/models/unet.py,own_unet3d.py,pelvinext.py | models/ | Clases reales, sin rediseño | 3×3 forward/backward, baseline exacto |
| Training/cli/engine.py,data.py | Training/engine.py,datasets.py | Entrenamiento/resume y loaders | smoke/mini/resume |
| Training/preprocessing.py,augmentation*.py | Functions/ | HU y transformaciones sincronizadas | HU sintético/FOV |
| Dataset_Generation/scripts/{geometry,masks,sampling,roi_review_policy}.py | Dataset_Generation/ | Asociación/rasterización/alias aprobados | fixture y regeneración real |
| Function/mask_struct.contour_points_to_mask | Dataset_Generation/rasterization.py | Primitiva geométrica exacta, import externo eliminado | máscaras bit a bit |
| Training/cli/inference.py y Evaluation/scripts/cli_dicom.py | Inference/ | Inferencia CT sin GT | P003/P086 y aislamiento |
| Evaluation/scripts/cli_rtstruct.py y verificador independiente | DICOM/ | RTSTRUCT nuevo con metadatos válidos | roundtrip |
| Dataset canónico/config/splits/source_private | Data/manifests/ | Identidad, revisión y particiones congeladas | hashes/regeneración |
| Baseline seleccionado | checkpoints/baseline/ | Pesos autorizados y configuración portable | SHA256 y predicciones |

Los scripts de migración operan sobre el proyecto anterior SOLO para crear esta copia; no se distribuyen como dependencias. El código portable no añade sys.path hacia fuentes antiguas. main.py queda SOLO para entrenar. No se copian54runs, óptica adaptativa ni snapshots experimentales indiscriminados.
