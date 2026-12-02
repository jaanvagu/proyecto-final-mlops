# Proyecto final MLOps: reconocimiento de dígitos

**Universidad Icesi — Machine Learning Operations**

## Integrantes

- Jairo Andrés Valencia — A00429914
- Juan Camilo Macías Navarrete — A00427476

## ¿Qué hace el proyecto?

La aplicación recibe una imagen de dígitos escritos a mano, muestra la imagen y predice los números que encuentra. Utiliza un modelo LeNet entrenado con MNIST y convertido al formato ONNX.

El modelo y los datos de prueba están en un bucket privado de Google Cloud Storage, fuera de GitHub. Cada imagen procesada correctamente genera un registro con la fecha, los dígitos y su confianza. Los registros se guardan en archivos separados para desarrollo y producción; la imagen no se guarda en el bucket.

## Ambientes

- **Desarrollo:** rama `dev` y servicio [digitos-dev](https://digitos-dev-km56kd7t3q-uc.a.run.app). Sus resultados se guardan en `predicciones_dev.txt`.
- **Producción:** rama `prod` y servicio [digitos-prod](https://digitos-prod-km56kd7t3q-uc.a.run.app). Sus resultados se guardan en `predicciones_prod.txt`.

Para probar la aplicación, abre uno de los enlaces, selecciona una imagen con dígitos escritos a mano y envíala. La página muestra la imagen y las predicciones.

## ¿Cómo funciona el flujo automático?

Al hacer un **push** a `dev` o `prod`, GitHub Actions:

1. Se autentica en Google Cloud mediante Workload Identity Federation, sin guardar una clave de cuenta de servicio en GitHub.
2. Descarga el modelo y los datos de prueba del bucket.
3. Ejecuta las pruebas automáticas. Si fallan, el flujo se detiene.
4. Construye una imagen Docker y comprueba que la aplicación inicia.
5. Publica la imagen en Artifact Registry y despliega el servicio de Cloud Run correspondiente a la rama.

Las ejecuciones se pueden consultar en la pestaña [Actions](https://github.com/jaanvagu/proyecto-final-mlops/actions) del repositorio.

## Pruebas

Las pruebas verifican que el modelo reconozca un dígito conocido y alcance al menos un **97 % de exactitud** con las imágenes de prueba. También comprueban el registro de predicciones y el manejo de escrituras simultáneas. En una evaluación previa, el modelo obtuvo un 99 % de exactitud en 1.000 imágenes de prueba de MNIST.

## Ejecutar en el computador

Se necesita Python 3.12 y acceso autorizado al bucket para descargar el modelo y los datos. Desde la carpeta del proyecto, después de autenticarse en Google Cloud CLI:

```bash
gcloud storage cp gs://mlops-digitos-cogent-516502-s3/mi_modelo.onnx .
gcloud storage cp gs://mlops-digitos-cogent-516502-s3/datos_prueba_mnist.npz .
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python app.py
```

Abre `http://127.0.0.1:8080` en el navegador. En esta ejecución local, sin configurar el bucket y el archivo de predicciones, los resultados no se guardan en Cloud Storage.

## Ejecutar con Docker

Con Docker instalado y `mi_modelo.onnx` descargado en la carpeta del proyecto:

```bash
docker build -t reconocimiento-digitos .
docker run --rm -p 8081:8080 reconocimiento-digitos
```

Abre `http://localhost:8081`. Para detener el contenedor, presiona `Ctrl+C` en la terminal.

## Archivos principales

- `app.py`: aplicación web y procesamiento de las imágenes.
- `registro.py`: guardado de las predicciones en Cloud Storage.
- `tests/`: pruebas del modelo y del registro.
- `Dockerfile` y `requirements.txt`: construcción de la imagen y dependencias.
- `.github/workflows/pruebas.yml`: pruebas, construcción y despliegue automáticos.
