"""Pruebas del registro sin conectarse al bucket real."""
import json
import unittest
from unittest.mock import MagicMock, patch

from google.api_core.exceptions import NotFound, PreconditionFailed
from registro import guardar_prediccion


class PruebasRegistro(unittest.TestCase):
    @patch('registro.storage.Client')
    def test_crea_el_archivo_y_guarda_una_linea(self, cliente):
        objeto = cliente.return_value.bucket.return_value.blob.return_value
        objeto.reload.side_effect = NotFound('No existe todavía')
        guardar_prediccion('bucket', 'predicciones_dev.txt', [{'numero': 7}])
        texto = objeto.upload_from_string.call_args.args[0]
        self.assertEqual(json.loads(texto)['predicciones'], [{'numero': 7}])
        self.assertTrue(texto.endswith('\n'))
        self.assertEqual(objeto.upload_from_string.call_args.kwargs['if_generation_match'], 0)

    @patch('registro.time.sleep')
    @patch('registro.storage.Client')
    def test_reintenta_sin_perder_una_escritura_concurrente(self, cliente, espera):
        objeto = cliente.return_value.bucket.return_value.blob.return_value
        objeto.reload.side_effect = [NotFound('Sin archivo'), None]
        objeto.generation = 2
        objeto.download_as_text.return_value = '{"anterior": true}\n'
        objeto.upload_from_string.side_effect = [PreconditionFailed('Cambió'), MagicMock()]
        guardar_prediccion('bucket', 'predicciones_dev.txt', [{'numero': 3}])
        texto = objeto.upload_from_string.call_args.args[0]
        self.assertEqual(len(texto.splitlines()), 2)
        self.assertEqual(objeto.upload_from_string.call_args.kwargs['if_generation_match'], 2)


if __name__ == '__main__':
    unittest.main()
