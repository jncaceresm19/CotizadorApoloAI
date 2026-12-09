"""Modelo de precio del cotizador 3D (logica pura, sin inferencia).

Separado de main.py para poder testear el calculo sin cargar los modelos
TFLite. El objeto se modela como una cascara: el material depende del area de
superficie y del espesor de pared, NO del volumen de la caja envolvente.
Modelar el volumen lleno sobreestima piezas huecas (cascos, macetas, figuras)
en un orden de magnitud.
"""

import os


# --- MATERIALES ---
DENSIDAD_G_CM3 = {"pla": 1.24, "pla+": 1.24, "abs": 1.04, "abs+": 1.04}
PRECIO_KG_CLP = {"pla": 20000, "pla+": 22000, "abs+": 28000, "abs": 26000}

# --- MODELO DE CASCARA ---
# Fraccion del area de la caja envolvente que ocupa la superficie de la pieza.
COEF_SUPERFICIE = {"simple": 0.55, "medio": 0.62, "complejo": 0.70, "compleja": 0.70}
# Merma por soportes, adhesion y reintentos, segun complejidad.
MERMA_SOPORTE = {"simple": 1.10, "medio": 1.25, "complejo": 1.35, "compleja": 1.35}

# --- USO / IMPRESION ---
CONFIG_USO = {
    "Decorativo": {"pared_mm": 1.2, "vel_g_h": 12.0, "merma_extra": 1.0},
    "Funcional":  {"pared_mm": 2.0, "vel_g_h": 10.0, "merma_extra": 1.05},
    "Prototipo":  {"pared_mm": 1.2, "vel_g_h": 13.0, "merma_extra": 1.0},
    "Exterior":   {"pared_mm": 2.4, "vel_g_h": 9.0,  "merma_extra": 1.1},
    "Otro":       {"pared_mm": 1.6, "vel_g_h": 11.0, "merma_extra": 1.05},
}
COSTO_HORA_MAQUINA = 600
COSTO_BASE = 3500
TIEMPO_SETUP_H = 0.33
GRAMOS_MINIMOS = 5.0


def _env_int(nombre, default=0):
    try:
        return int(float(os.getenv(nombre, default)))
    except (TypeError, ValueError):
        return default


# Minimo comercial por pedido (no por unidad). 0 = sin piso.
PRECIO_MINIMO_PEDIDO = _env_int("PRECIO_MINIMO_PEDIDO", 0)


def calcular_precio(h, w, l, cantidad, material, uso, complejidad, color=None):
    """Calcula gramos, tiempo y precio a partir de la caja envolvente (cm).

    Funcion pura: no depende de TFLite ni del estado del servicio.
    """
    cfg = CONFIG_USO.get(uso, CONFIG_USO["Decorativo"])
    densidad = DENSIDAD_G_CM3.get(material, DENSIDAD_G_CM3["pla+"])
    costo_g = (PRECIO_KG_CLP.get(material, 22000) / 1000.0) * 1.05
    coef = COEF_SUPERFICIE.get(complejidad, COEF_SUPERFICIE["medio"])

    superficie_caja_cm2 = 2 * (h * w + h * l + w * l)
    superficie_estimada_cm2 = superficie_caja_cm2 * coef
    pared_cm = cfg["pared_mm"] / 10.0
    vol_pared_cm3 = superficie_estimada_cm2 * pared_cm

    merma_soporte = MERMA_SOPORTE.get(complejidad, MERMA_SOPORTE["medio"]) * cfg["merma_extra"]
    vol_material_cm3 = vol_pared_cm3 * merma_soporte

    gramos_1_pieza = max(vol_material_cm3 * densidad, GRAMOS_MINIMOS)
    gramos_total = gramos_1_pieza * cantidad

    tiempo_1 = (gramos_1_pieza / cfg["vel_g_h"]) + TIEMPO_SETUP_H
    if color and "alta" in color.lower():
        tiempo_1 *= 1.8
    tiempo_total = tiempo_1 * cantidad

    precio_unit = int(gramos_1_pieza * costo_g + tiempo_1 * COSTO_HORA_MAQUINA + COSTO_BASE)
    precio_total = int(gramos_total * costo_g + tiempo_total * COSTO_HORA_MAQUINA + COSTO_BASE)

    # Minimo comercial una sola vez por pedido; nunca un piso por unidad que
    # aplaste todos los objetos chicos al mismo valor.
    if PRECIO_MINIMO_PEDIDO:
        precio_total = max(precio_total, PRECIO_MINIMO_PEDIDO)
    precio_unit = round(precio_total / cantidad) if cantidad else precio_total

    return {
        "volumen_caja_cm3": round(h * w * l, 1),
        "gramos_1_pieza": round(gramos_1_pieza, 1),
        "gramos_estimados": round(gramos_total, 1),
        "tiempo_estimado_horas": round(tiempo_total, 2),
        "tiempo_unitario_horas": round(tiempo_1, 2),
        "precio_unitario_clp": precio_unit,
        "precio_clp": precio_total,
        "detalle": {
            "costo_filamento": int(gramos_total * costo_g),
            "costo_tiempo_maquina": int(tiempo_total * COSTO_HORA_MAQUINA),
            "costo_base": COSTO_BASE,
        },
    }
