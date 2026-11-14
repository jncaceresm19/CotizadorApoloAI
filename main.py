from fastapi import FastAPI, UploadFile, Form, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import numpy as np
from PIL import Image, ImageOps
import io
import asyncio
import os

from ai_edge_litert.interpreter import Interpreter

APOLO_API_KEY = os.getenv("APOLO_API_KEY", "cambia-esta-clave-en-render")

def get_ip(request: Request):
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return get_remote_address(request)

limiter = Limiter(key_func=get_ip)
app = FastAPI(title="ApoloVibes Cotizador 3D")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# 1 solo a la vez, TFLite no es thread-safe
semaforo = asyncio.Semaphore(1)
MAX_FILE_MB = 5

@app.get("/health")
def health():
    return {"status": "ok", "modelos": "cargados"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://apolovibes3d.cl", "https://www.apolovibes3d.cl", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CARGA MODELOS ---
def cargar_modelo(path_modelo, path_clases):
    interpreter = Interpreter(model_path=path_modelo)
    interpreter.allocate_tensors()
    with open(path_clases, "r") as f:
        clases = [c.strip() for c in f.read().split(",") if c.strip()]
    return interpreter, clases

interpreter_mat, clases_mat = cargar_modelo("modelo_material.tflite", "modelo_material_clases.txt")
interpreter_comp, clases_comp = cargar_modelo("modelo_complejidad.tflite", "modelo_complejidad_clases.txt")

# --- CONFIGURACION REAL APOLOVIBES ---
DENSIDAD_G_CM3 = {"pla": 1.24, "pla+": 1.24, "abs": 1.04, "abs+": 1.04}
PRECIO_KG_CLP = {"pla": 20000, "pla+": 22000, "abs+": 28000, "abs": 26000}
FACTOR_OCUPACION = {"simple": 0.18, "medio": 0.32, "complejo": 0.48, "compleja": 0.48}
CONFIG_USO = {
    "Decorativo": {"relleno": 0.15, "pared_mm": 1.2, "vel_g_h": 12.0, "merma_extra": 1.0},
    "Funcional":  {"relleno": 0.25, "pared_mm": 2.0, "vel_g_h": 10.0, "merma_extra": 1.05},
    "Prototipo":  {"relleno": 0.15, "pared_mm": 1.2, "vel_g_h": 13.0, "merma_extra": 1.0},
    "Exterior":   {"relleno": 0.35, "pared_mm": 2.4, "vel_g_h": 9.0,  "merma_extra": 1.1},
    "Otro":       {"relleno": 0.30, "pared_mm": 1.6, "vel_g_h": 11.0, "merma_extra": 1.05},
}
COSTO_HORA_MAQUINA = 600 
COSTO_BASE = 3500 
TIEMPO_SETUP_H = 0.33

def predecir(interpreter, clases, imagen_bytes):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(imagen_bytes))).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="El archivo no es una imagen valida")
    img = img.resize((224, 224), Image.BICUBIC)
    img_array = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0]
    idx = int(np.argmax(pred))
    return clases[idx].lower(), float(pred[idx])

@app.get("/")
def home():
    return {"status": "Cotizador 3D ApoloVibes activo - v2 preciso"}

@app.post("/cotizar")
@limiter.limit("1/minute")
@limiter.limit("5/hour")
async def cotizar(
    request: Request,
    file: UploadFile,
    alto: float = Form(...),
    ancho: float = Form(...),
    largo: float = Form(...),
    unidad: str = Form("cm"),
    cantidad: int = Form(1),
    uso: str = Form("Decorativo"),
    material_usuario: str = Form(None),
    color: str = Form(None)
):
    # 1. API KEY - solo tu web puede llamar
    if request.headers.get("x-apolo-key") != APOLO_API_KEY:
        raise HTTPException(status_code=401, detail="No autorizado")

    # 2. Validacion de inputs
    if unidad.lower() not in ["cm", "mm"]:
        raise HTTPException(status_code=400, detail="Unidad debe ser cm o mm")
    if not (1 <= cantidad <= 20):
        raise HTTPException(status_code=400, detail="Cantidad debe ser entre 1 y 20")
    if uso not in CONFIG_USO:
        uso = "Decorativo"
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    img_bytes = await file.read()
    if len(img_bytes) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Foto muy grande, maximo 5MB")
    if len(img_bytes) == 0:
        raise HTTPException(status_code=400, detail="Archivo vacio")
    
    async with semaforo:
        mult = 0.1 if unidad.lower() == "mm" else 1.0
        h, w, l = alto * mult, ancho * mult, largo * mult

        # Medidas reales: 0.5cm a 100cm
        if not (0.5 <= h <= 100 and 0.5 <= w <= 100 and 0.5 <= l <= 100):
            raise HTTPException(status_code=400, detail="Medidas deben ser entre 0.5 y 100 cm")

        mat_input = (material_usuario or "").lower().strip()
        if mat_input in ["", "no estoy seguro", "no lo se", "no estoy seguro"]:
            material, conf_mat = predecir(interpreter_mat, clases_mat, img_bytes)
        else:
            material = mat_input
            conf_mat = 1.0
        
        if material not in DENSIDAD_G_CM3:
            material = "pla+"

        complejidad, conf_comp = predecir(interpreter_comp, clases_comp, img_bytes)
        complejidad = complejidad.lower()
        if complejidad not in FACTOR_OCUPACION:
            complejidad = "medio"

        cfg = CONFIG_USO.get(uso, CONFIG_USO["Decorativo"])
        densidad = DENSIDAD_G_CM3[material]
        factor_ocup = FACTOR_OCUPACION[complejidad]
        costo_g = (PRECIO_KG_CLP.get(material, 22000) / 1000.0) * 1.05

        vol_caja_cm3 = h * w * l
        vol_real_cm3 = vol_caja_cm3 * factor_ocup
        vol_pared = vol_real_cm3 * 0.18
        vol_relleno = vol_real_cm3 * 0.82 * cfg["relleno"]
        vol_material_cm3 = vol_pared + vol_relleno

        merma_soporte = {"simple": 1.10, "medio": 1.25, "complejo": 1.35, "compleja": 1.35}[complejidad]
        merma_soporte *= cfg["merma_extra"]

        gramos_1_pieza = vol_material_cm3 * densidad * merma_soporte
        gramos_1_pieza = max(gramos_1_pieza, 8.0)
        gramos_total = gramos_1_pieza * cantidad
        
        tiempo_1 = (gramos_1_pieza / cfg["vel_g_h"]) + TIEMPO_SETUP_H
        if color and "alta" in color.lower():
            tiempo_1 *= 1.8
        tiempo_total = tiempo_1 * cantidad

        precio_unit = int(gramos_1_pieza * costo_g + tiempo_1 * COSTO_HORA_MAQUINA + COSTO_BASE)
        precio_total = int(gramos_total * costo_g + tiempo_total * COSTO_HORA_MAQUINA + COSTO_BASE)
        precio_unit = max(precio_unit, 7000)
        precio_total = max(precio_total, 7000 * cantidad)

        return {
            "material_detectado": material,
            "confianza_material": round(conf_mat, 2),
            "complejidad": complejidad,
            "confianza_complejidad": round(conf_comp, 2),
            "uso_detectado": uso,
            "volumen_caja_cm3": round(vol_caja_cm3, 1),
            "gramos_1_pieza": round(gramos_1_pieza, 1),
            "gramos_estimados": round(gramos_total, 1),
            "tiempo_estimado_horas": round(tiempo_total, 2),
            "tiempo_unitario_horas": round(tiempo_1, 2),
            "precio_unitario_clp": precio_unit,
            "precio_clp": precio_total,
            "detalle": {
                "costo_filamento": int(gramos_total * costo_g),
                "costo_tiempo_maquina": int(tiempo_total * COSTO_HORA_MAQUINA),
                "costo_base": COSTO_BASE * cantidad
            }
        }