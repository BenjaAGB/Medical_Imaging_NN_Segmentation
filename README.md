# nn_segmentation_ct
Herramienta privada y portable de **investigación**, sin validación clínica. `main.py` sirve exclusivamente para entrenar U-Net5, PelviNeXt-A y PelviNeXt-C. Cada otro proceso dispone de un programa independiente. No ejecuta colas ni entrenamientos automáticamente.

## Instalación y ejecución
Desde esta carpeta, en un servidor nuevo:
```bash
conda env create -f environment.yml
conda run --no-capture-output -n mi python -m pip install -e . --no-deps
conda run --no-capture-output -n mi python -m pytest -q tests
conda run --no-capture-output -n mi python main.py --help
```
El manifiesto de entorno es una receta; no se creó otro Conda durante la aceptación. Las pruebas se ejecutaron realmente en `mi`: Python 3.10.15, PyTorch 2.14.1+cu132 en RTX6000Ada, pydicom3.0.2. Ver `reports/environment_tested.json`. Para CUDA seleccione un wheel compatible con su controlador antes de instalar. La igualdad bit a bit se demostró con ese entorno; otras GPU/versiones necesitan repetir la prueba.

## Programas independientes
Todos los comandos siguientes se ejecutan desde la raíz del nuevo repositorio. No escriba en Originales ni en checkpoints congelados.
```bash
# Inspección y regeneración: use una carpeta nueva si Procesados ya existe
conda run --no-capture-output -n mi python -m Dataset_Generation.inspect_dicom --source Data/Originales --output outputs/inventory.json
conda run --no-capture-output -n mi python -m Dataset_Generation.build_dataset --source Data/Originales --output Data/Procesados_nuevo --config configs/dataset_build.yaml
conda run --no-capture-output -n mi python -m Dataset_Generation.validate_dataset --root Data/Procesados_nuevo
# main.py SOLO entrena; dry-run no escribe ni entrena
conda run --no-capture-output -n mi python main.py --config configs/train/unet5_25d.yaml --dry-run
conda run --no-capture-output -n mi python main.py --config configs/train/unet5_25d.yaml --device cuda:0 --epochs 100 --output outputs/runs/unet5_nuevo
# Evaluación, inferencia sin GT y DICOM
conda run --no-capture-output -n mi python -m Evaluation.evaluate --preset baseline_unet5_25d --split val --device cuda:0 --output outputs/evaluation/nueva
conda run --no-capture-output -n mi python -m Inference.infer_dicom --preset baseline_unet5_25d --dicom-dir Data/Originales/P003 --device cuda:0 --output outputs/predictions/nueva
conda run --no-capture-output -n mi python -m DICOM.export_rtstruct --prediction-dir outputs/predictions/nueva --output outputs/dicom/nueva.dcm --allow-partial
conda run --no-capture-output -n mi python -m DICOM.verify_rtstruct --rtstruct outputs/dicom/nueva.dcm --dicom-dir Data/Originales/P003 --prediction-dir outputs/predictions/nueva --output outputs/dicom/nueva_verificacion.json
```
`--allow-partial` declara explícitamente la cobertura incompleta de strict2.5D: no convierte los extremos sin inferir en negativos clínicos. Ver docs/inference_rtstruct.md.

## Datos y pesos privados incluidos
La entrega privada contiene 100 pacientes, 14.969 archivos CT/RTSTRUCT (7.904.218.008 bytes), hashes y decisiones verificadas. P099 no tiene RTSTRUCT y no se suministra como caso anotado. Se regeneraron desde DICOM 14.841 planos únicos, 4.473 muestras2D, 4.471 muestras2.5D y volúmenes nativos con validez por vóxel. Los splits70/15/15 permanecen fijos. Ver Data/manifests/ y reports/migration_acceptance.md.

El baseline congelado está en `checkpoints/baseline/best.pth`, con configuración y lock adyacentes. Los checkpointsA/C propios y externos son privados. No se copiaron los54 entrenamientos completos ni se repitieron.

## Traslado y publicación
Copie **la carpeta completa** para conservar datos y pesos autorizados. Las rutas persistentes son relativas; no hay symlinks ni imports del proyecto de origen. Para regenerar, también se necesitan los manifiestos/splits privados incluidos.
```bash
conda run --no-capture-output -n mi python -m scripts.isolation_acceptance --output reports/isolation_nueva.json
conda run --no-capture-output -n mi python -m scripts.check_github_safety
conda run --no-capture-output -n mi python -m scripts.package_repository --kind public --output outputs/nn_segmentation_ct_code.zip
# Privado, archivo grande: ejecutar únicamente con espacio suficiente
conda run --no-capture-output -n mi python -m scripts.package_repository --kind private --include-processed --output outputs/nn_segmentation_ct_private.tar
```
El ZIP de código excluye datos, pesos y reportes de pacientes. No equivale a autorización legal de publicación. No hay push ni remoto. Consultar docs/github_release.md y NOTICE.md.

Documentación: [CLI](docs/cli_manual.md), [protocolo](docs/dataset_protocol.md), [baseline](docs/baseline_reproduction.md), [benchmarks](docs/benchmark_protocol.md), [DICOM](docs/inference_rtstruct.md), [aceptación](reports/migration_acceptance.md), [árbol completo](docs/tree.txt).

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

Última aceptación después del traslado: **82 tests privados aprobados**, dos configuraciones reales acotadas con checkpoints y reanudación, baseline bit a bit en P003/P086 y métricas validation congeladas idénticas. Los scripts de datos, evaluación, referencias preentrenadas e inferencia/RTSTRUCT se ejecutaron desde la ubicación independiente. Consulte reports/desktop_migration_20261202/resumen_ejecutivo.md. Git está preparado técnicamente sin datos/pesos; la licencia pública del código propio sigue pendiente de decisión del titular.
