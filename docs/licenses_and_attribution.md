# Derechos, dependencias y atribución

La licencia pública del código propio aún no fue elegida por su titular. Se conserva NOTICE.md; esta tarea no inventa una licencia MIT/Apache para el proyecto. Puede prepararse el Git local sin conceder derechos nuevos. Antes de hacer público el repositorio, el titular debe confirmar la autorización y elegir los términos aplicables.

Las dependencias se instalan como paquetes, no se redistribuyen sus fuentes completas: PyTorch, NumPy, SciPy, scikit-image, pydicom, Matplotlib, PyYAML, pandas y psutil. Sus licencias originales y versiones están disponibles en las distribuciones instaladas y en requirements-tested.txt.

CADS y TotalSegmentator se usan únicamente con pesos publicados para inferencia. El suministro privado CADS conserva código Apache2 y pesos de investigación CC BY-NC-SA4.0; los pesos TotalSegmentator tasktotal conservan sus condiciones Apache2. No se incluyen pesos, fuentes privadas descargadas ni resultados de pacientes en el Git/ZIP de código. Consultar docs/benchmark_protocol.md y los manifiestos/licencias locales de checkpoints/external antes de trasladar esos activos a terceros.

Las utilidades históricas del proyecto se migraron con procedencia documentada en docs/migration_inventory.md y los hashes privados. La separación del código no concede por sí sola permiso para compartir CT, RTSTRUCT, geometría identificable, etiquetas o modelos entrenados. No hay publicación automática.
