# Traslado privado y futura publicación
El repositorio local nuevo es independiente; no hay remoto ni push. `.gitignore` excluye Data, checkpoints, outputs, reports, DICOM,volúmenes,pesos,logs y secretos. Las fixtures en tests son código generador sintético,no archivosde pacientes. La carpeta privada contiene DICOM originales con datos sensibles: los seudónimos en nombres de carpeta no anonimizan los tagsDICOM.

`scripts.check_github_safety` inspecciona candidatos publicables y, si hayGit, verifica también que ningún archivo privado estétrackeado; no hacegitadd. Comprueba extensiones,tamaños,symlinks,rutasde servidor ymodificación de importpath. No reemplaza una revisiónmanual dePHI, derechos ylicencias. Nunca ejecutar `git add -f Data checkpoints`.

`scripts.package_repository --kind public` produce unZIPsolo de códigoconfigdocs tras elscanner; no publica nada y omite datos, pesos y reportes. La licencia del código propio está pendiente de decisión del titular: NOTICE.md no otorga permiso público nuevo. CADS researchnoes comercial; revisar manifiestos/licenciasantes de trasladar pesos.

`scripts.package_repository --kind private --include-processed` prepara unTARlocal con código,fuentesCT/RTprivadas,manifiestos,pesos ydatosregenerados. Si se omite --include-processed, el receptor debe regenerar yverificar. No crea symlinks ni sigue enlaces. Requiere espacio suficiente y custodia segura; no se generó unTARgigante innecesario durante la aceptación. Puede copiarla carpeta completa por uncanalprivado autorizado. No se añadieron54runs.

Después de instalar dependencias y suministrar activosprivados, ejecutarpytest,isolation_acceptance y SHA delbaseline. Repetir igualdad de probabilidades en el nuevo hardware antes de afirmar reproducción exacta. Las rutas salientes y fingerprints documentados mantienen trazabilidad sin depender del proyecto anterior.

El escáner también reconoce la firma DICM aunque se cambie la extensión, patrones de credenciales y posibles UID privados en documentos de configuración. No detecta toda la información identificable. La revisión de contenido y autorización legal sigue siendo necesaria antes de publicar.

La aceptación de esta entrega también se ejecutó con `--forbid-root ..` para bloquear el proyecto de origen completo, no solo la carpeta nueva. En un servidor trasladado, el valor predeterminado bloquea únicamente la carpeta fuente del repositorio; puede ampliarse con esa opción sin depender de nombres o rutas del servidor anterior.
