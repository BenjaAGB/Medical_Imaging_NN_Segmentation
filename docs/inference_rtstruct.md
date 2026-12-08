# CT nuevo → probabilidades → máscaras → RTSTRUCT
El lector inspecciona FileMeta para excluir RTSTRUCT antes de leer su contenido. Solo CT monoframe compatibles, una serie inequívoca y FrameOfReferenceUID coherente. Valida IOP,IPP,PixelSpacing,rejilla y ordena por proyecciónsobre normal. HU se reconstruye mediante RescaleSlope/Intercept. CTsinGT nunca carga máscaras expertas,niloss_valid,niContourData. Los UID y source_ct_private permanecen privados.

Strict2.5D predice solo cortes con contexto físico bilateral válido<=5mm. Probabilidades de planos sininferir permanecenNaN, coverage=False y estadoexplícito; las máscaras ceroallí son placeholders fuera decobertura, **no etiquetas de fondo**. P003134planos→132inferidos;P086155→153. El exportadorrechaza cobertura incompleta salvo --allow-partial y entonces referencia solo el subvolumen declarado, nunca afirmaexportar todoelCT.

Políticaexperimental opcional:
```bash
conda run --no-capture-output -n mi python -m Inference.infer_dicom --preset baseline_unet5_25d --dicom-dir Data/Originales/P003 --edge-policy replicate_nearest --device cuda:0 --output outputs/predictions/P003_experimental
```
Duplica únicamente la entrada central en el lado ausente; no duplica máscaras, no creaGT ni altera los lotesstrict interiores. Requiere evidencia técnica sellada y elSHA exactodelbaseline. La evidencia previa de simulación16casos/4pacientes mostró una pequeña pérdidaDice0,83738→0,83354, porloque no esbaseline ni validación clínica. La extrapolación real en extremos no tieneGTverificada suficiente; se marcaexperimental. Otros checkpoints no reciben automáticamente permiso parausar esta política.

El RTSTRUCT se crea desde CT: seisROI de IA exclusivamente, sin copiar contornos expertos de plantilla. NuevosSOP/SeriesInstanceUID, ImplementationClassUID válido, referencias deFrame/Study/CTexactas, contornos LPS coherentes. No se hereda el ImplementationUID inválido de plantillas históricas. Se soporta plantilla solo para compatibilidadgeométrica, no para extraer máscaras. Por confidencialidad exporta identificadoresRESEARCH; esto debe integrarse y revisarse explícitamente enunTPSantes de cualquieruso.

Reimportación independiente transforma polígonos físicos por la afín y rasteriza; los tests incluyen agujeros, islas,CToblicuo,UIDyparidad. Se exige cero píxeles distintos en el subvolumendeclarado. Pixelroundtrip y conformidad de UID **no equivalen** a aceptaciónTPS ni validaciónclínica. EnhancedCTmultiframe, series ambiguas, rejilla irregular3D y CADSoblicuo no están validados. No declarar dosis/uso terapéutico autorizado.

Cada exportación guarda `roundtrip.json` con el hash del RTSTRUCT y del manifiesto de inferencia, directorio de predicción relativo, geometría nativa, forma exportada, índices inferidos/omitidos, UID de estudio/serie/frame y cortes CT exportados, seis ROI y advertencias de cobertura/TPS. Estos metadatos son privados. El ejemplo técnico enriquecido está en `outputs/dicom/QA_P003.dcm` y `outputs/dicom/QA_P003/roundtrip.json`.
