"""Pruebas del modelo ONNX con imágenes de prueba de MNIST."""
import unittest

import numpy as np
import onnxruntime as ort


class PruebasModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = ort.InferenceSession('mi_modelo.onnx', providers=['CPUExecutionProvider'])
        with np.load('datos_prueba_mnist.npz', allow_pickle=False) as datos:
            imagenes = datos['imagenes']
            cls.etiquetas = datos['etiquetas']
        # El modelo espera imágenes de 32x32 con un canal y valores entre 0 y 1.
        cls.entradas = np.pad(imagenes, ((0, 0), (2, 2), (2, 2))).astype(np.float32)[..., None] / 255.0

    def predecir(self, imagenes):
        nombre_entrada = self.modelo.get_inputs()[0].name
        return self.modelo.run(None, {nombre_entrada: imagenes})[0]

    def test_respuesta_para_un_digito_conocido(self):
        # La primera imagen de prueba representa un 7.
        self.assertEqual(int(self.etiquetas[0]), 7)
        resultado = self.predecir(self.entradas[:1])
        self.assertEqual(resultado.shape, (1, 10))
        self.assertTrue(np.isfinite(resultado).all())
        self.assertEqual(int(resultado.argmax(axis=1)[0]), 7)

    def test_exactitud_minima(self):
        resultados = self.predecir(self.entradas)
        predicciones = resultados.argmax(axis=1)
        exactitud = float(np.mean(predicciones == self.etiquetas))
        print(f'\nExactitud en {len(self.etiquetas)} imágenes: {exactitud:.2%}')
        self.assertGreaterEqual(exactitud, 0.97, 'La exactitud bajó del 97 %.')


if __name__ == '__main__':
    unittest.main()
