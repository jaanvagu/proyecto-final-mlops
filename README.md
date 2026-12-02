# Proyecto final MLOps: reconocimiento de dígitos

**Universidad Icesi — Machine Learning Operations**

## Integrantes

- Jairo Andrés Valencia — A00429914
- Juan Camilo Macías Navarrete — A00427476

## Proyecto

Una aplicación recibe una imagen con números escritos a mano y usa un modelo ONNX para reconocerlos. El modelo y los datos de prueba se guardan en un bucket de Google Cloud, fuera del repositorio.

GitHub Actions descarga los archivos, ejecuta las pruebas y, si pasan, construye y publica la imagen Docker. La rama `dev` despliega la imagen en Cloud Run después de las pruebas; el ambiente `prod` está en preparación. Cada imagen procesada en desarrollo registra la fecha y sus predicciones en `predicciones_dev.txt` dentro del bucket; no se guarda la foto.
