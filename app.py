"""Aplicación local para reconocer dígitos escritos a mano."""
import base64
import os

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, render_template_string, request

from registro import guardar_prediccion

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
modelo = ort.InferenceSession('mi_modelo.onnx', providers=['CPUExecutionProvider'])

PAGINA = '''
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Reconocimiento de dígitos | Proyecto final MLOps</title>
  <style>
    * {box-sizing: border-box}
    body {margin: 0; background: #f6f6fc; color: #292a38; font-family: system-ui, sans-serif; line-height: 1.5}
    header {background: #39396f; color: white; padding: 1.3rem 1.5rem}
    .cabecera, main {max-width: 760px; margin: auto}
    .etiqueta {color: #d3d5ff; font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase}
    h1 {font-size: clamp(1.7rem, 5vw, 2.5rem); line-height: 1.1; margin: .45rem 0}
    header p {margin: .4rem 0; color: #e4e4fa}
    main {padding: 1.5rem 1rem 3rem}
    .tarjeta {background: white; border: 1px solid #e4e4f0; border-radius: 14px; padding: 1.4rem; margin-bottom: 1rem; box-shadow: 0 4px 18px #39396f0a}
    h2 {font-size: 1.15rem; margin: 0 0 .5rem}
    p {margin: .4rem 0 1rem} .ayuda {color: #66697b; font-size: .94rem}
    form {display: flex; flex-wrap: wrap; align-items: center; gap: .8rem}
    input {max-width: 100%; font: inherit; color: #444}
    button {background: #5454e9; color: white; border: 0; padding: .7rem 1.2rem; border-radius: 8px; font: inherit; font-weight: 650; cursor: pointer}
    button:hover {background: #4242c4} button:focus-visible, input:focus-visible {outline: 3px solid #4cb978; outline-offset: 3px}
    .imagen-cargada {display: block; max-width: 100%; max-height: 420px; object-fit: contain; margin: 1rem auto; border-radius: 8px}
    .prediccion {font-size: 1.8rem; font-weight: 750; color: #39396f; letter-spacing: .08em}
    .acento {display: inline-block; background: #dcf3e3; color: #215b38; border-radius: 99px; padding: .2rem .65rem; font-size: .8rem; font-weight: 650}
    .error {color: #a12a37} ul {padding-left: 1.2rem} footer {color: #77798a; font-size: .82rem; text-align: center}
  </style>
</head>
<body>
  <header><div class="cabecera">
    <div class="etiqueta">Universidad Icesi · Proyecto final MLOps</div>
    <h1>Reconocimiento de dígitos</h1>
    <p>Un modelo para leer números escritos a mano.</p>
  </div></header>
  <main>
    <section class="tarjeta">
      <h2>Prueba el modelo</h2>
      <p class="ayuda">Sube una foto con los números separados, escritos en oscuro sobre una hoja clara.</p>
      <form method="post" enctype="multipart/form-data">
        <input type="file" name="imagen" accept="image/png,image/jpeg" aria-label="Seleccionar imagen de números" required>
        <button type="submit">Reconocer números</button>
      </form>
      {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
    </section>
    {% if imagen_cargada %}
    <section class="tarjeta"><h2>Imagen cargada</h2>
      <img class="imagen-cargada" src="data:image/jpeg;base64,{{ imagen_cargada }}" alt="Imagen que subiste para reconocer los números">
    </section>
    {% endif %}
    {% if resultados %}
    <section class="tarjeta"><span class="acento">Predicción completada</span><h2>Resultado</h2>
      <p class="ayuda">De izquierda a derecha:</p>
      <p class="prediccion">{{ resultados | map(attribute='numero') | join(' - ') }}</p>
      <ul>{% for r in resultados %}<li>Número {{ loop.index }}: <strong>{{ r.numero }}</strong> · confianza: {{ r.confianza }} %</li>{% endfor %}</ul>
      <small class="ayuda">La confianza es una estimación del modelo, no una garantía de acierto.</small>
    </section>
    {% endif %}
    <footer>Jairo Andrés Valencia · Juan Camilo Macías</footer>
  </main>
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
    resultados, error, imagen_cargada, estado_http = None, None, None, 200
    if request.method == 'POST':
        archivo = request.files.get('imagen')
        if not archivo or not archivo.filename:
            error = 'Selecciona una imagen para continuar.'
        else:
            try:
                contenido = archivo.read()
                resultados = reconocer(contenido)
                imagen = cv2.imdecode(np.frombuffer(contenido, dtype=np.uint8), cv2.IMREAD_COLOR)
                alto, ancho = imagen.shape[:2]
                if max(alto, ancho) > 1200:
                    escala = 1200 / max(alto, ancho)
                    imagen = cv2.resize(imagen, (max(1, round(ancho * escala)), max(1, round(alto * escala))), interpolation=cv2.INTER_AREA)
                _, miniatura = cv2.imencode('.jpg', imagen)
                imagen_cargada = base64.b64encode(miniatura).decode('ascii')
                if not resultados:
                    error = 'No encontramos números. Prueba con una foto más clara.'
                elif os.environ.get('ARCHIVO_PREDICCIONES'):
                    try:
                        guardar_prediccion(os.environ['BUCKET_PREDICCIONES'],
                                           os.environ['ARCHIVO_PREDICCIONES'], resultados)
                    except Exception:
                        app.logger.exception('No se pudo guardar la predicción')
                        resultados = None
                        estado_http = 503
                        error = 'No pudimos guardar la predicción. Intenta de nuevo.'
            except ValueError as exc:
                error = str(exc)
    return render_template_string(PAGINA, resultados=resultados, error=error, imagen_cargada=imagen_cargada), estado_http


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', '8080')), debug=False)
