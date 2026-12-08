# Referencias externas: inferencia, nunca entrenamiento
Los adaptadores no entrenan ni hacen fine-tuning. Las llamadas de red de requests quedan bloqueadas y los pesos deben suministrarse localmente. No se suben CT ni se habilita telemetría. Si falta el paquete/peso, se reporta UNAVAILABLE.

|Modelo|Publicación/repositorio y pesos|Licencia|Órganos comparables aquí|
|---|---|---|---|
|TotalSegmentator2.11.0|https://github.com/wasserth/TotalSegmentator ; weights tasktotal https://github.com/wasserth/TotalSegmentator/tree/v2.11.0 ; paper https://doi.org/10.1148/ryai.230024|tasktotal Apache2.0; revisar términos de otras tareas|VEJIGA urinary_bladder|
|CADS researchv1.0.0|https://github.com/murong-xu/CADS ; pesos y SHA reales en checkpoints/external/cads/download_manifest.json|códigoApache2, pesosresearchCCBY-NC-SA4.0|VEJIGA,RECTO,VS|

El suministro privado incluye solo archivos necesarios, sourcecommitlicencias y manifests de descarga. Las URL/SHA específicos son los del manifiesto original copiado; no se presume un checkpoint universal de nnU-Net. nnunetv2 es una dependencia de inferencia de los pesos publicados, no un modelo propio ni un entrenamientonuevo.

EntradaCT regular→NIfTI en coordenadasLPS originales→preprocesamiento del modelo→inversión hacia rejillaCT original. Se verifica origen,espaciado,dirección yshape. CADS usa las tareas553/556, restauración oficial, sinpostprocesamiento morfológico añadido; su inversión oblicua no está validada y se rechaza. TotalSeg compara solo urinary_bladder; femur no equivale automáticamente a cabezas femorales de RT y no se puntúa como FEMURDER/IZQ. BULBO y VS no se inventan donde el modelo no los ofrece. Una salida ceropara un órgano no soportado no cuenta como fondo acertado.

Se ejecutó inferencia real enP003 y una comparación pareada limitada a sus centralesvalidation yloss_valid. Es un piloto de funcionamiento, no una nueva evaluación de toda la cohorte ni un rankingmacro6. Ver outputs/external/comparison_P003/comparison_ROI.csv. Cada entrada cuentaTP/FP/FN sobre exactamente los mismos planos evaluables; GTdesconocida excluida. Para otra cohorte cambie explícitamentepatients yprediction_root delconfig. Valores publicados en otras cohortes nunca se presentan como resultados nuestros.

Después del traslado, el adaptador CADS ejecuta copias SHA256-verificadas de los dos módulos upstream dentro de la salida de cada predicción. Esto mantiene sus temporales y bytecode fuera de checkpoints. No se cambia el algoritmo ni los pesos. Se detectaron variaciones de4píxeles de VEJIGA y, en otra repetición,8píxeles totales (4VEJIGA/4RECTO) entre inferencias con entrada preprocesada byte a byte idéntica; la repetibilidad externa no se declara bit a bit. El baseline propio sí conserva igualdad exacta. Los detalles y métricas nuevas están en reports/desktop_migration_20261202/.
