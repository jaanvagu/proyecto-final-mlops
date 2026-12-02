"""Aplicación local para reconocer dígitos escritos a mano."""
import base64
import os

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, render_template_string, request

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
modelo = ort.InferenceSession('mi_modelo.onnx', providers=['CPUExecutionProvider'])

PAGINA = '''
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Reconocimiento de dígitos</title>
  <style>
    body {font-family: system-ui, sans-serif; max-width: 650px; margin: 3rem auto; padding: 0 1rem; line-height: 1.5; color: #222}
    button {background: #2458ad; color: white; border: 0; padding: .7rem 1.2rem; border-radius: .4rem; cursor: pointer}
    input {margin: 1rem 0} .resultado {background: #f0f5ff; padding: 1rem; border-radius: .5rem}
    .imagen-cargada {display: block; max-width: 100%; max-height: 420px; object-fit: contain; margin: 1rem auto; border-radius: .4rem}
  </style>
</head>
<body>
  <h1>Reconocimiento de dígitos</h1>
  <p>Sube una foto con números separados, escritos en oscuro sobre una hoja clara.</p>
  <form method="post" enctype="multipart/form-data">
    <input type="file" name="imagen" accept="image/png,image/jpeg" required>
    <button type="submit">Reconocer números</button>
  </form>
  {% if error %}<p role="alert">{{ error }}</p>{% endif %}
  {% if imagen_cargada %}
  <h2>Imagen cargada</h2>
  <img class="imagen-cargada" src="data:image/jpeg;base64,{{ imagen_cargada }}" alt="Imagen que subiste para reconocer los números">
  {% endif %}
  {% if resultados %}
  <div class="resultado"><h2>Resultado</h2>
    <p>De izquierda a derecha: <strong>{{ resultados | map(attribute='numero') | join(' - ') }}</strong></p>
    <ul>{% for r in resultados %}<li>Número {{ loop.index }}: {{ r.numero }} (confianza: {{ r.confianza }} %)</li>{% endfor %}</ul>
    <small>La confianza es una estimación del modelo, no una garantía de acierto.</small>
  </div>
  {% endif %}
</body>
</html>
'''


def reconocer(archivo):
    datos = np.frombuffer(archivo, dtype=np.uint8)
    imagen = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if imagen is None:
        raise ValueError('No se pudo leer la imagen. Usa un archivo JPG o PNG.')
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    borrosa = cv2.GaussianBlur(gris, (5, 5), 0)
    _, binaria = cv2.threshold(borrosa, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    limpia = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
    limpia = cv2.morphologyEx(limpia, cv2.MORPH_CLOSE, kernel)
    contornos, _ = cv2.findContours(limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    alto, ancho = limpia.shape
    cajas = sorted((cv2.boundingRect(c) for c in contornos
                    if cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3] >= 0.001 * alto * ancho),
                   key=lambda caja: caja[0])
    resultados = []
    for x, y, w, h in cajas:
        recorte = limpia[y:y+h, x:x+w]
        tamano = (max(1, round(w * 20 / h)), 20) if h > w else (20, max(1, round(h * 20 / w)))
        recorte = cv2.resize(recorte, tamano, interpolation=cv2.INTER_AREA)
        h2, w2 = recorte.shape
        arriba, izquierda = (28 - h2) // 2, (28 - w2) // 2
        recorte = cv2.copyMakeBorder(recorte, arriba, 28 - h2 - arriba, izquierda,
                                    28 - w2 - izquierda, cv2.BORDER_CONSTANT, value=0)
        recorte = cv2.copyMakeBorder(recorte, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        entrada = recorte.astype(np.float32)[None, :, :, None] / 255.0
        salida = modelo.run(None, {modelo.get_inputs()[0].name: entrada})[0][0]
        resultados.append({'numero': int(salida.argmax()), 'confianza': round(float(salida.max()) * 100, 2)})
    return resultados


@app.route('/', methods=['GET', 'POST'])
def inicio():
    resultados, error, imagen_cargada = None, None, None
    if request.method == 'POST':
        archivo = request.files.get('imagen')
        if not archivo or not archivo.filename:
            error = 'Selecciona una imagen para continuar.'
        else:
            try:
                contenido = archivo.read()
                resultados = reconocer(contenido)
                imagen = cv2.imdecode(np.frombuffer(contenido, dtype=np.uint8), cv2.IMREAD_COLOR)
                _, miniatura = cv2.imencode('.jpg', imagen)
                imagen_cargada = base64.b64encode(miniatura).decode('ascii')
                if not resultados:
                    error = 'No encontramos números. Prueba con una foto más clara.'
            except ValueError as exc:
                error = str(exc)
    return render_template_string(PAGINA, resultados=resultados, error=error, imagen_cargada=imagen_cargada)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', '8080')), debug=False)
