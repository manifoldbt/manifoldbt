"""Chargement du module natif sous licence, quand la roue en porte un.

Doit tourner avant le premier ``from manifoldbt._native import ...``.
"""
import importlib.machinery
import importlib.util
import os
import sys
import time
import warnings

_BLOB = "_native_pro.bin"
_NOM = "manifoldbt._native"

#: Vrai quand le module sous licence est en place dans ce processus.
ACTIF = False

#: Duree du chargement (secondes); ``None`` quand la roue n'en porte pas.
DUREE = None


def charger():
    """Rend vrai si le module sous licence est en place. Ne leve jamais."""
    global ACTIF, DUREE
    blob = os.path.join(os.path.dirname(os.path.abspath(__file__)), _BLOB)
    if not os.path.exists(blob):
        return False
    debut = time.perf_counter()
    from manifoldbt import _native as clair

    ouvrir = getattr(clair, "_open_sealed_module", None)
    if ouvrir is None:
        return False
    try:
        chemin = ouvrir(blob)
    except Exception:
        chemin = None
    if chemin is None:
        DUREE = time.perf_counter() - debut
        return False
    os.environ["_MANIFOLDBT_SECOND_MODULE"] = "1"
    charge = False
    try:
        # Loader explicite : le chemin peut ne pas porter d'extension (memfd).
        loader = importlib.machinery.ExtensionFileLoader(_NOM, chemin)
        spec = importlib.util.spec_from_file_location(_NOM, chemin, loader=loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        charge = True
    except Exception as exc:
        DUREE = time.perf_counter() - debut
        warnings.warn(
            f"manifoldbt: the licensed engine could not be loaded ({exc}); "
            "running with Community features.",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    finally:
        os.environ.pop("_MANIFOLDBT_SECOND_MODULE", None)
        try:
            clair._forget_sealed_module(chemin, charge)
        except Exception:
            pass
    sys.modules[_NOM] = module
    setattr(sys.modules["manifoldbt"], "_native", module)
    try:
        clair._pause_renewal()
    except Exception:
        pass
    ACTIF = True
    DUREE = time.perf_counter() - debut
    return True
