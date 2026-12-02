"""Registro de una línea por imagen procesada en Cloud Storage."""
import json
import time
from datetime import datetime, timezone

from google.api_core.exceptions import NotFound, PreconditionFailed, TooManyRequests
from google.cloud import storage


def guardar_prediccion(bucket, archivo, resultados):
    linea = json.dumps({
        'fecha': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'predicciones': resultados,
    }, ensure_ascii=False) + '\n'
    objeto = storage.Client().bucket(bucket).blob(archivo)

    # Cloud Storage reemplaza objetos completos: la generación evita pisar otra escritura.
    for intento in range(8):
        try:
            try:
                objeto.reload()
                generacion = int(objeto.generation)
                anterior = objeto.download_as_text(if_generation_match=generacion)
            except NotFound:
                generacion, anterior = 0, ''
            objeto.upload_from_string(anterior + linea, content_type='text/plain; charset=utf-8',
                                      if_generation_match=generacion)
            return
        except (PreconditionFailed, TooManyRequests):
            time.sleep(min(0.5 * (2 ** intento), 4))
    raise RuntimeError('No fue posible guardar la predicción después de varios intentos.')
