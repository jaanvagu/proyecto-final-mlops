# Proyecto final MLOps: reconocimiento de dígitos

**Universidad Icesi — Machine Learning Operations**

## Integrantes

- Jairo Andrés Valencia — A00429914
- Juan Camilo Macías Navarrete — A00427476

## Proyecto

Una aplicación recibe una imagen con números escritos a mano y usa un modelo ONNX para reconocerlos. El modelo y los datos de prueba se guardan en un bucket de Google Cloud, fuera del repositorio.

GitHub Actions descarga los archivos, ejecuta las pruebas y, si pasan, construye y publica la imagen Docker. Cada push a `dev` o `prod` despliega su imagen en un servicio separado de Cloud Run después de las pruebas. Cada imagen procesada registra la fecha y sus predicciones en `predicciones_dev.txt` o `predicciones_prod.txt`, según el ambiente; no se guarda la foto.
