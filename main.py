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

# --- CONFIGURACION Y MODELO DE PRECIO ---
# El calculo vive en precio.py (funcion pura) para poder testearlo sin cargar
# los modelos TFLite. Modela la pieza como cascara, no como bloque solido.
from precio import CONFIG_USO, COEF_SUPERFICIE, DENSIDAD_G_CM3, calcular_precio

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
        if complejidad not in COEF_SUPERFICIE:
            complejidad = "medio"

        resultado = calcular_precio(
            h=h,
            w=w,
            l=l,
            cantidad=cantidad,
            material=material,
            uso=uso,
            complejidad=complejidad,
            color=color,
        )

        return {
            "material_detectado": material,
            "confianza_material": round(conf_mat, 2),
            "complejidad": complejidad,
            "confianza_complejidad": round(conf_comp, 2),
            "uso_detectado": uso,
            "volumen_caja_cm3": resultado["volumen_caja_cm3"],
            "gramos_1_pieza": resultado["gramos_1_pieza"],
            "gramos_estimados": resultado["gramos_estimados"],
            "tiempo_estimado_horas": resultado["tiempo_estimado_horas"],
            "tiempo_unitario_horas": resultado["tiempo_unitario_horas"],
            "precio_unitario_clp": resultado["precio_unitario_clp"],
            "precio_clp": resultado["precio_clp"],
            "detalle": resultado["detalle"],
        }