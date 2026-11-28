"""Permite ejecutar los scripts sin instalar el paquete: añade la raíz del repositorio a la ruta."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
