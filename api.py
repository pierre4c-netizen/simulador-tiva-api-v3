# =====================================================================
# api.py — FastAPI Backend Unificado de TIVA Flow v2.2.0 (Render / GitHub)
# Contrato 100% canónico (sin llaves legacy) concordante con Notebook y Flutter
# Soporte completo 7 fármacos (IV + Sevoflurano, Isoflurano y Desflurano PBPK),
# /catalogo (con categorias_ui_1f), /simular, /simular-multi (67 interacciones + pEEG/NSRI) y /laboratorio
# =====================================================================
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import numpy as np
from scipy.integrate import odeint

from catalogos import (
    CATALOGO_FARMACOS,
    RANGOS_CLINICOS,
    PD_CONFIG,
    INHAL_PBPK_CONSTANTES,
    SEVO_PBPK_CONSTANTES,
    es_inhalatorio,
    calcular_mac_inhalatorio_mapleson,
    calcular_mac_sevo_mapleson,
    obtener_todas_categorias_ui_1f,
)
from farmaco_math import FarmacoMatematica, get_pk_params, clean_arr
from sevo_pbpk import (
    resolver_ke0_sevo,
    simular_sevoflurano_1f,
    simular_sevoflurano_pbpk_1f,
    proyectar_stop_sevo_pbpk,
)
from motor_1f import IsobolasDispatcher, evaluar_modelo_pd, calcular_superficie_3d_1f
from motor_multi import MULTI_INTERACCIONES, MULTI_FARMACOS_META, simular_multi_api
from motor_lab import evaluar_escenario, _salidas_pk_para_farmaco, _entradas_pares_para_farmaco
from motor_tci_1f import (
    obtener_catalogo_tci_1f,
    calcular_tiempos_tci_1f_api,
    simular_tci_1f_api,
    replanificar_tci_1f_dinamico_api,
    simular_tci_1f_stop_api,
)
from motor_itci import (
    obtener_catalogo_itci,
    simular_itci_2f_api,
    simular_itci_3f_api,
    replanificar_itci_dinamico_api,
    simular_itci_stop_api,
)


def _to_dict(obj) -> Dict[str, Any]:
    return obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()


def _clean_nd(obj, decimals: int = 4):
    """Convierte arreglos NumPy N-D a listas JSON seguras (NaN/Inf/None -> None)."""
    if obj is None:
        return None
    arr = np.asarray(obj, dtype=float)
    if arr.ndim == 0:
        val = float(arr)
        return round(val, decimals) if np.isfinite(val) else None
    return [_clean_nd(sub, decimals) for sub in arr]


app = FastAPI(title="TIVA Flow API Motor Matemático", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Error interno del motor ({type(exc).__name__}): {exc}"},
        headers={"Access-Control-Allow-Origin": "*"},
    )


# =====================================================================
# 1. ESQUEMAS DE ENTRADA (CONTRATO CANÓNICO v3.0.0 (LLAVES JUPYTER 1:1))
# =====================================================================
class EventoTIVA(BaseModel):
    tipo: str
    ini_min: float
    fin_min: float
    tasa_ug_min: float = 0.0
    # Campos opcionales para Sevoflurano (estándar o PBPK Lerou-Mapleson 2001)
    dial_pct: Optional[float] = None
    fgf_lmin: Optional[float] = None
    fr_rpm: Optional[float] = None
    vt_ml: Optional[float] = None


class PeticionSimulacion(BaseModel):
    dilucion_ug_ml: Optional[float] = None
    farmaco: str = "Fentanilo"
    peso_kg: float
    altura_cm: float
    edad_anos: float
    sexo: str
    modelo_pk: str
    ke0_tpeak: str
    eventos: List[EventoTIVA]
    minutos_simulacion: int = 1440
    modelo_3d: str = "Ninguna"
    isobolograma_2d: str = "Ninguno"
    tipo_grafico_iso: str = "Clásico"
    # Campos opcionales nuevos (ignorados por builds anteriores de Flutter)
    t_stop_min: Optional[float] = None
    stop_dial_pct: float = 0.0
    stop_fgf_lmin: float = 12.0


class ConfigFarmacoMulti(BaseModel):
    modelo_pk: str
    ke0_tpeak: str = "Ninguno"
    eventos: List[EventoTIVA] = Field(default_factory=list)
    dilucion_ug_ml: Optional[float] = None


class PeticionSimulacionMulti(BaseModel):
    peso_kg: float
    altura_cm: float
    edad_anos: float
    sexo: str
    farmacos: Dict[str, ConfigFarmacoMulti]
    interaccion: str = "Ninguno"
    minutos_simulacion: int = 120
    dilucion_ug_ml: Optional[float] = None
    t_eval_min: float = 15.0


class PeticionLaboratorio(BaseModel):
    farmaco: str
    modelo_pk: str
    ke0_str: str = "Ninguno"
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    edad_anos: float = 40.0
    sexo: str = "Masculino"
    dilucion: float = 50.0
    eventos: List[Dict[str, Any]]
    ejes: List[Dict[str, Any]]  # [{"nombre": "Tiempo (min)", "valores": [0, 1, ...]}]
    salidas: List[str]
    t_sim_default: float = 60.0
    pd_model: Optional[str] = None
    iso_model: Optional[str] = None
    co_fijo: float = 1.5
    eeg_sel: str = "Automático"
    umbral_ce: float = 1.0
    t_stop: Optional[float] = None
    c50: Optional[float] = None
    align_stop: bool = False
    norm_stop: bool = False


# =====================================================================
# 2. ENDPOINT DE SALUD Y CATÁLOGO
# =====================================================================
@app.get("/")
def health():
    return {"status": "ok", "service": "TIVA Flow API", "version": "3.0.0"}


@app.get("/catalogo")
def obtener_catalogo(edad_anos: float = 40.0, peso_kg: float = 70.0) -> Dict[str, Any]:
    return {
        "version": "3.0.0",
        "farmacos": CATALOGO_FARMACOS,
        "categorias_ui_1f": obtener_todas_categorias_ui_1f(edad=edad_anos, peso=peso_kg),
        "rangos_clinicos": RANGOS_CLINICOS,
        "pd_config": PD_CONFIG,
        "multi_interacciones": list(MULTI_INTERACCIONES.keys()),
        "multi_farmacos_meta": MULTI_FARMACOS_META,
        "lab_salidas_pk": {f: _salidas_pk_para_farmaco(f) for f in CATALOGO_FARMACOS},
        "lab_entradas": {f: _entradas_pares_para_farmaco(f) for f in CATALOGO_FARMACOS},
        "tci_1f": obtener_catalogo_tci_1f(),
        "itci": obtener_catalogo_itci(),
    }


# =====================================================================
# 3. ENDPOINT PRINCIPAL /simular (7 FÁRMACOS — CONTRATO CANÓNICO v3.0.0 (LLAVES JUPYTER 1:1))
# =====================================================================
@app.post("/simular")
def calcular_simulacion_completa(datos: PeticionSimulacion) -> Dict[str, Any]:
    FM = FarmacoMatematica
    farmaco = datos.farmaco
    if farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {farmaco}")

    modelo_pk_norm = datos.modelo_pk
    max_evento_min = max([e.fin_min for e in datos.eventos]) if datos.eventos else 60
    minutos_totales = max(datos.minutos_simulacion, int(max_evento_min) + 60)
    t_sim = np.linspace(0.0, float(minutos_totales), (minutos_totales * 10) + 1)

    insev_arr = None
    mac_arr = None
    pbpk_info = None
    proyeccion_stop = None
    sol_16 = None

    iso_2d_norm = datos.isobolograma_2d or "Ninguno"
    modelo_3d_norm = datos.modelo_3d or "Ninguna"

    # --- A. SIMULACIÓN PK (IV vs Inhalatorios Estándar/PBPK: Sevo, Iso, Des) ---
    if es_inhalatorio(farmaco):
        c_inh = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
        dial_max = float(c_inh["dial_max_pct"])
        mac_edad = calcular_mac_inhalatorio_mapleson(datos.edad_anos, farmaco)
        es_pbpk = "PBPK" in str(modelo_pk_norm or "")
        defs = c_inh["defaults_evento"]

        if es_pbpk:
            tramos_pbpk = []
            last_fr, last_tv = defs["fr"], defs["tv"]
            for ev in datos.eventos:
                if ev.ini_min < ev.fin_min:
                    dial_raw = ev.dial_pct if ev.dial_pct is not None else ev.tasa_ug_min
                    dial_v = max(0.0, min(dial_max, float(dial_raw)))
                    fgf_v = ev.fgf_lmin if ev.fgf_lmin is not None else defs["fgf"]
                    fr_v = ev.fr_rpm if ev.fr_rpm is not None else defs["fr"]
                    tv_v = ev.vt_ml if ev.vt_ml is not None else defs["tv"]
                    tramos_pbpk.append((float(ev.ini_min), float(ev.fin_min), dial_v, float(fgf_v), float(fr_v), float(tv_v)))
                    last_fr, last_tv = float(fr_v), float(tv_v)

            insev_arr, Cp, Ce, mac_arr, sol_16, pbpk_info = simular_sevoflurano_pbpk_1f(
                t_sim, tramos_pbpk, datos.peso_kg, datos.altura_cm, datos.sexo, datos.edad_anos,
                farmaco=farmaco,
            )
            if datos.t_stop_min is not None:
                proyeccion_stop = proyectar_stop_sevo_pbpk(
                    sol_16, t_sim, datos.t_stop_min,
                    datos.peso_kg, datos.altura_cm, datos.sexo, datos.edad_anos,
                    dial_stop=datos.stop_dial_pct, fgf_stop=datos.stop_fgf_lmin,
                    fr_actual=last_fr, tv_actual=last_tv,
                    farmaco=farmaco,
                )
        else:
            ke0_s = resolver_ke0_sevo(datos.ke0_tpeak)
            tramos_s = [
                (float(ev.ini_min), float(ev.fin_min), max(0.0, float(ev.dial_pct if ev.dial_pct is not None else ev.tasa_ug_min)))
                for ev in datos.eventos if ev.ini_min < ev.fin_min
            ]
            Cp, Ce = simular_sevoflurano_1f(t_sim, tramos_s, ke0_s)
            mac_arr = Cp / max(0.05, mac_edad)
            if datos.t_stop_min is not None:
                u50 = round(0.34 * mac_edad, 2)
                u95 = round(0.18 * mac_edad, 2)
                idx_now = int(np.abs(t_sim - datos.t_stop_min).argmin())
                ce_now = float(Ce[idx_now])
                if ke0_s <= 0.0 or ce_now <= 0.0:
                    t50, t95 = 0.0, 0.0
                else:
                    t50 = float(np.log(ce_now / u50) / ke0_s) if ce_now > u50 else 0.0
                    t95 = float(np.log(ce_now / u95) / ke0_s) if ce_now > u95 else 0.0
                proyeccion_stop = {
                    "mac_edad": float(mac_edad),
                    "umbral_50_ce": float(u50),
                    "umbral_95_ce": float(u95),
                    "t_despertar_50_min": t50 if t50 <= 720.0 else None,
                    "etsev_al_50": None,
                    "t_despertar_95_min": t95 if t95 <= 720.0 else None,
                    "etsev_al_95": None,
                    "dial_stop": 0.0,
                    "fgf_stop": float(datos.stop_fgf_lmin),
                    "fr_rpm": defs["fr"],
                    "vt_ml": defs["tv"],
                }
    else:
        k10, k12, k21, k13, k31, ke0, V1, V2, V3 = get_pk_params(
            farmaco, modelo_pk_norm, datos.ke0_tpeak,
            datos.peso_kg, datos.altura_cm, datos.sexo, datos.edad_anos
        )
        escala_conc = 0.001 if farmaco == "Propofol" else 1.0

        if not datos.eventos or V1 <= 0.0:
            Cp = np.zeros_like(t_sim, dtype=float)
            Ce = np.zeros_like(t_sim, dtype=float)
        else:
            def ode_sys(y, t_ode):
                x1, x2, x3, ce = y
                entrada_total = sum(
                    ev.tasa_ug_min for ev in datos.eventos
                    if ev.ini_min <= t_ode < ev.fin_min or (t_ode == ev.fin_min and ev.fin_min == float(minutos_totales))
                )
                dx1 = entrada_total - (k10 + k12 + k13) * x1 + k21 * x2 + k31 * x3
                return [dx1, k12 * x1 - k21 * x2, k13 * x1 - k31 * x3, ke0 * ((x1 / V1) * escala_conc - ce)]

            puntos_criticos = sorted(list({
                t for ev in datos.eventos for t in (ev.ini_min, ev.fin_min) if 0.0 <= t <= float(minutos_totales)
            }))
            sol = odeint(ode_sys, [0.0, 0.0, 0.0, 0.0], t_sim, tcrit=puntos_criticos if puntos_criticos else None)
            Cp = np.clip((sol[:, 0] / V1) * escala_conc, 0.0, None)
            Ce = np.clip(sol[:, 3], 0.0, None)

    # --- B. ALERTAS CLÍNICAS ---
    torax_lenoso = np.zeros_like(t_sim, dtype=bool)
    depresion_resp = np.zeros_like(t_sim, dtype=bool)
    apnea = np.zeros_like(t_sim, dtype=bool)
    if farmaco == "Fentanilo":
        grad_cp = np.gradient(Cp, t_sim)
        is_rig = False
        for i in range(len(t_sim)):
            if not is_rig and Cp[i] >= 21.5 and grad_cp[i] > 0.1:
                is_rig = True
            elif is_rig and Cp[i] <= 6.9:
                is_rig = False
            torax_lenoso[i] = is_rig
        depresion_resp = Ce >= 1.0
    elif farmaco == "Remifentanilo":
        apnea = Ce >= 1.5

    # --- C. MODELOS FARMACODINÁMICOS (100% CANÓNICOS, SIN ALIAS LEGACY) ---
    pd_arrays: Dict[str, list] = {}
    cat_f = CATALOGO_FARMACOS[farmaco]
    modelos_pd_puros = []
    for k_pd in ("modelos_pd", "modelos_pd_adulto", "modelos_pd_pediatrico"):
        for m in cat_f.get(k_pd, []):
            if m != "Ninguno" and m not in modelos_pd_puros:
                modelos_pd_puros.append(m)

    for nm in modelos_pd_puros:
        arr = evaluar_modelo_pd(nm, farmaco, Ce, Cp, datos.edad_anos)
        if nm == "Indice BIS con delay (Eleveld 2018 / Edad)":
            delay_min = float(FM.eleveld_2018_bis_delay_min(datos.edad_anos))
            arr = np.interp(t_sim - delay_min, t_sim, arr, left=93.0)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        pd_arrays[nm] = np.round(arr, 2).tolist()

    # --- D. ISÓBOLAS CLÁSICAS 2D (TODOS LOS 5 FÁRMACOS VIA IsobolasDispatcher) ---
    pico_pk = float(max(np.max(Cp), np.max(Ce))) if len(Cp) > 0 else 0.0
    base_max = pico_pk * 1.1 if pico_pk > 0 else 10.0
    if farmaco == "Ketamina":
        ce_y_clasico = np.linspace(0.0, max(base_max, 1000.0), 120)
    elif farmaco == "Remifentanilo":
        max_y = max(base_max, 15.0)
        corte_bajo = min(3.0, max_y)
        ce_y_clasico = np.unique(np.round(np.concatenate([
            np.linspace(0.0, corte_bajo, 100),
            np.linspace(corte_bajo, max_y, 60)
        ]), 4))
    elif es_inhalatorio(farmaco):
        min_y_gas = 12.0 if farmaco == "Desflurano" else 6.0
        ce_y_clasico = np.linspace(0.0, max(base_max, min_y_gas), 100)
    else:
        ce_y_clasico = np.linspace(0.0, max(base_max, 15.0), 100)

    isobolas_clasicas: Dict[str, Any] = {"ce_farmaco": ce_y_clasico.tolist()}
    iso_catalogo = [i for i in cat_f.get("isobologramas", []) if i != "Ninguno"]
    iso_res_cache = {}
    for iso_nom in iso_catalogo:
        r_cls = IsobolasDispatcher.calcular_2d(iso_nom, ce_y_clasico, 0.0, datos.edad_anos, farmaco)
        iso_res_cache[iso_nom] = r_cls
        # En Jonkman 2018, mantener convención legacy Flutter (ce_50=Vent 50%, ce_95=Vent 80%)
        if "Jonkman" in iso_nom:
            isobolas_clasicas[iso_nom] = {"ce_50": clean_arr(r_cls["x95"]), "ce_95": clean_arr(r_cls["x50"])}
        else:
            isobolas_clasicas[iso_nom] = {"ce_50": clean_arr(r_cls["x50"]), "ce_95": clean_arr(r_cls["x95"])}

    # --- E. MODO DINÁMICO 2D (CON pEEG Y NSRI PROYECTADO) ---
    # Opción A: inhalatorios usan etGAS% (Cp) en isobologramas y proyecciones pEEG/NSRI
    conc_iso = Cp if es_inhalatorio(farmaco) else Ce

    grafico_dinamico_iso: Dict[str, Any] = {"activo": False}
    if iso_2d_norm not in ("Ninguno", "Ninguna") and iso_2d_norm in iso_res_cache and datos.tipo_grafico_iso != "Clásico":
        r_dyn = IsobolasDispatcher.calcular_2d(
            iso_2d_norm,
            conc_iso,
            float(conc_iso[-1]) if len(conc_iso) > 0 else 0.0,
            datos.edad_anos,
            farmaco,
        )
        req50_arr = r_dyn["x95"] if "Jonkman" in iso_2d_norm else r_dyn["x50"]
        req95_arr = r_dyn["x50"] if "Jonkman" in iso_2d_norm else r_dyn["x95"]
        base_50 = float(r_dyn["base_50"]) if r_dyn.get("base_50") is not None else np.nan
        base_95 = float(r_dyn["base_95"]) if r_dyn.get("base_95") is not None else np.nan
        unit = r_dyn["unit"]
        nombre_droga = iso_2d_norm.split(" ")[0]
        etiqueta_droga = "etSEV" if nombre_droga == "Sevoflurano" else nombre_droga
        curvas = []

        if "Requerimiento" in datos.tipo_grafico_iso:
            curvas.append({"nombre": f"Req. 50% ({unit})", "color": "#ba68c8", "es_linea_punteada": True, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(req50_arr)})
            curvas.append({"nombre": f"Req. 95% ({unit})", "color": "#7b1fa2", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(req95_arr)})

            tipo_iso = datos.tipo_grafico_iso
            if any(kw in tipo_iso for kw in ("BIS", "PSI", "SE ", "RE ", "NSRI")):
                is_prop = "Propofol" in iso_2d_norm
                is_sevo = "Sevoflurano" in iso_2d_norm
                is_fent = "Fentanilo" in iso_2d_norm
                is_remi = "Remifentanilo" in iso_2d_norm
                bis50_arr, bis95_arr, lbl_eeg = None, None, "BIS"

                if "NSRI" in tipo_iso:
                    lbl_eeg = "NSRI"
                    if farmaco == "Propofol" and is_remi:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(0.0, conc_iso, req50_arr), FM.hannivoort_2016_nsri(0.0, conc_iso, req95_arr)
                    elif farmaco == "Propofol" and is_sevo:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(req50_arr, conc_iso, 0.0), FM.hannivoort_2016_nsri(req95_arr, conc_iso, 0.0)
                    elif farmaco == "Sevoflurano" and is_remi:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(conc_iso, 0.0, req50_arr), FM.hannivoort_2016_nsri(conc_iso, 0.0, req95_arr)
                    elif farmaco == "Sevoflurano" and is_prop:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(conc_iso, req50_arr, 0.0), FM.hannivoort_2016_nsri(conc_iso, req95_arr, 0.0)
                    elif farmaco == "Remifentanilo" and is_prop:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(0.0, req50_arr, conc_iso), FM.hannivoort_2016_nsri(0.0, req95_arr, conc_iso)
                    elif farmaco == "Remifentanilo" and is_sevo:
                        bis50_arr, bis95_arr = FM.hannivoort_2016_nsri(req50_arr, 0.0, conc_iso), FM.hannivoort_2016_nsri(req95_arr, 0.0, conc_iso)
                elif farmaco == "Propofol":
                    if is_fent:
                        if "Wiczling" in tipo_iso:
                            bis50_arr, bis95_arr = FM.wiczling_2016_prop_principal_bis(req50_arr, conc_iso), FM.wiczling_2016_prop_principal_bis(req95_arr, conc_iso)
                        elif "Bienert" in tipo_iso:
                            bis50_arr, bis95_arr = FM.bienert_2020_prop_principal_bis(req50_arr, conc_iso), FM.bienert_2020_prop_principal_bis(req95_arr, conc_iso)
                        elif "Jeleazcov" in tipo_iso:
                            bis50_arr, bis95_arr = FM.jeleazcov_2008_prop_principal_bis(req50_arr, conc_iso, "Fentanilo"), FM.jeleazcov_2008_prop_principal_bis(req95_arr, conc_iso, "Fentanilo")
                    elif is_remi:
                        if "PSI" in tipo_iso:
                            lbl_eeg = "PSI"
                            bis50_arr, bis95_arr = FM.kuizenga_2019_prop_principal_prob(req50_arr, conc_iso), FM.kuizenga_2019_prop_principal_prob(req95_arr, conc_iso)
                        elif "Bouillon" in tipo_iso:
                            bis50_arr, bis95_arr = FM.bouillon_2004_prop_principal_bis(req50_arr, conc_iso), FM.bouillon_2004_prop_principal_bis(req95_arr, conc_iso)
                        elif "Jeleazcov" in tipo_iso:
                            bis50_arr, bis95_arr = FM.jeleazcov_2008_prop_principal_bis(req50_arr, conc_iso, "Remifentanilo"), FM.jeleazcov_2008_prop_principal_bis(req95_arr, conc_iso, "Remifentanilo")
                elif farmaco == "Sevoflurano" and is_remi:
                    if "PSI" in tipo_iso:
                        lbl_eeg = "PSI"
                        bis50_arr, bis95_arr = FM.kuizenga_2019_sevo_principal_prob(req50_arr, conc_iso), FM.kuizenga_2019_sevo_principal_prob(req95_arr, conc_iso)
                    elif tipo_iso == "Requerimiento Dinámico BIS":
                        bis50_arr, bis95_arr = FM.manyam_2007_sevo_principal_bis(req50_arr, conc_iso), FM.manyam_2007_sevo_principal_bis(req95_arr, conc_iso)
                    elif "laringoscopia" in tipo_iso:
                        is_post = "post" in tipo_iso
                        if "SE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 97.1, 1.87, 16.2, (2.13 if is_post else 1.82), "SE"
                        elif "RE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 103.0, 2.08, 18.2, (2.24 if is_post else 1.88), "RE"
                        else: e0, gm, c50r, c50s, lbl_eeg = 89.5, 1.88, 27.3, (2.29 if is_post else 1.99), "BIS"
                        bis50_arr, bis95_arr = FM.heyse_2014_sevo_principal_prob(req50_arr, conc_iso, e0, c50s, c50r, gm), FM.heyse_2014_sevo_principal_prob(req95_arr, conc_iso, e0, c50s, c50r, gm)
                elif farmaco == "Fentanilo" and is_remi and "Jeleazcov" in tipo_iso:
                    bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(0.0, req50_arr, conc_iso), FM.jeleazcov_2008_bis(0.0, req95_arr, conc_iso)
                elif farmaco == "Remifentanilo" and is_fent and "Jeleazcov" in tipo_iso:
                    bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(0.0, conc_iso, req50_arr), FM.jeleazcov_2008_bis(0.0, conc_iso, req95_arr)
                elif farmaco == "Fentanilo" and is_prop:
                    if "Wiczling" in tipo_iso:
                        bis50_arr, bis95_arr = FM.wiczling_2016_bis(req50_arr, conc_iso), FM.wiczling_2016_bis(req95_arr, conc_iso)
                    elif "Bienert" in tipo_iso:
                        bis50_arr, bis95_arr = FM.bienert_2020_bis(req50_arr, conc_iso), FM.bienert_2020_bis(req95_arr, conc_iso)
                    elif "Jeleazcov" in tipo_iso:
                        bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(req50_arr, 0.0, conc_iso), FM.jeleazcov_2008_bis(req95_arr, 0.0, conc_iso)
                elif farmaco == "Remifentanilo":
                    if "PSI" in tipo_iso:
                        lbl_eeg = "PSI"
                        f_s = "Propofol" if is_prop else "Sevoflurano"
                        bis50_arr, bis95_arr = FM.kuizenga_2019_prob(req50_arr, f_s, "PSI", conc_iso), FM.kuizenga_2019_prob(req95_arr, f_s, "PSI", conc_iso)
                    elif is_prop and "Jeleazcov" in tipo_iso:
                        bis50_arr, bis95_arr = FM.jeleazcov_2008_bis(req50_arr, conc_iso, 0.0), FM.jeleazcov_2008_bis(req95_arr, conc_iso, 0.0)
                    elif is_prop and "BIS" in tipo_iso:
                        bis50_arr, bis95_arr = FM.bouillon_2004_bis(req50_arr, conc_iso), FM.bouillon_2004_bis(req95_arr, conc_iso)
                    elif is_sevo:
                        if tipo_iso == "Requerimiento Dinámico BIS":
                            bis50_arr, bis95_arr = FM.estimar_bis_global(req50_arr, conc_iso), FM.estimar_bis_global(req95_arr, conc_iso)
                        elif "laringoscopia" in tipo_iso:
                            is_post = "post" in tipo_iso
                            if "SE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 97.1, 1.87, 16.2, (2.13 if is_post else 1.82), "SE"
                            elif "RE " in tipo_iso: e0, gm, c50r, c50s, lbl_eeg = 103.0, 2.08, 18.2, (2.24 if is_post else 1.88), "RE"
                            else: e0, gm, c50r, c50s, lbl_eeg = 89.5, 1.88, 27.3, (2.29 if is_post else 1.99), "BIS"
                            bis50_arr, bis95_arr = FM.heyse_2014_prob(req50_arr, conc_iso, e0, c50s, c50r, gm), FM.heyse_2014_prob(req95_arr, conc_iso, e0, c50s, c50r, gm)

                if bis50_arr is not None and bis95_arr is not None:
                    curvas.append({"nombre": f"{lbl_eeg} si Req. 50%", "color": "#4dd0e1", "es_linea_punteada": True, "es_eje_secundario": True, "es_area": False, "datos": clean_arr(bis50_arr)})
                    curvas.append({"nombre": f"{lbl_eeg} si Req. 95%", "color": "#00acc1", "es_linea_punteada": False, "es_eje_secundario": True, "es_area": False, "datos": clean_arr(bis95_arr)})

        elif "Ahorro" in datos.tipo_grafico_iso:
            b50_ok = (not np.isnan(base_50)) and (base_50 > 0)
            b95_ok = (not np.isnan(base_95)) and (base_95 > 0)
            ahorro_50 = (1.0 - req50_arr / base_50) * 100.0 if b50_ok else np.zeros_like(conc_iso)
            ahorro_95 = (1.0 - req95_arr / base_95) * 100.0 if b95_ok else np.zeros_like(conc_iso)
            curvas.append({"nombre": "Ahorro 50% (%)", "color": "#ba68c8", "es_linea_punteada": True, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(ahorro_50)})
            curvas.append({"nombre": "Ahorro 95% (%)", "color": "#7b1fa2", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": False, "datos": clean_arr(ahorro_95)})

        elif "Contribución" in datos.tipo_grafico_iso:
            is_95 = "95%" in datos.tipo_grafico_iso
            req_arr = req95_arr if is_95 else req50_arr
            base_val = base_95 if is_95 else base_50
            ahorro_arr = np.clip((1.0 - req_arr / base_val) * 100.0, 0.0, 100.0) if (not np.isnan(base_val)) and (base_val > 0) else np.zeros_like(conc_iso)
            curvas.append({"nombre": f"Aporte {farmaco} (%)", "color": "#4caf50", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": True, "datos": clean_arr(ahorro_arr)})
            curvas.append({"nombre": f"Aporte {nombre_droga} (%)", "color": "#ff9800", "es_linea_punteada": False, "es_eje_secundario": False, "es_area": True, "datos": clean_arr(np.full_like(conc_iso, 100.0))})

        grafico_dinamico_iso = {
            "activo": True,
            "titulo_grafico": f"{datos.tipo_grafico_iso} - {iso_2d_norm}",
            "etiqueta_y": f"{etiqueta_droga} ({unit})" if "Requerimiento" in datos.tipo_grafico_iso else "Porcentaje (%)",
            "etiqueta_y2": ("NSRI Proyectado" if "NSRI" in datos.tipo_grafico_iso else "EEG Proyectado") if "Requerimiento" in datos.tipo_grafico_iso else None,
            "limite_y": 105.0 if "Requerimiento" not in datos.tipo_grafico_iso else None,
            "curvas": curvas,
        }

    # --- F. SUPERFICIE 3D UNIFICADA (5 FÁRMACOS) ---
    superficie_3d: Dict[str, Any] = {}
    if modelo_3d_norm not in ("Ninguna", "Ninguno") and modelo_3d_norm in isobolas_clasicas:
        superficie_3d = calcular_superficie_3d_1f(
            farmaco, modelo_3d_norm, datos.edad_anos, base_max,
            isobolas_clasicas[modelo_3d_norm]["ce_50"],
            isobolas_clasicas[modelo_3d_norm]["ce_95"],
            ce_y_clasico, res=25,
        )

    # --- G. RESPUESTA (100% RETROCOMPATIBLE + CAMPOS OPCIONALES NUEVOS) ---
    dosis_acum_mg = None
    dosis_acum_ml = None
    dosis_total_mg = None
    dosis_total_ml = None
    if not es_inhalatorio(farmaco):
        _cum_ug = np.zeros_like(t_sim, dtype=float)
        for _ev in datos.eventos:
            _a, _b, _r = float(_ev.ini_min), float(_ev.fin_min), float(_ev.tasa_ug_min)
            if _b > _a and _r > 0.0:
                _cum_ug += _r * np.clip(t_sim - _a, 0.0, _b - _a)
        _dil_def = {'Propofol': 10000.0, 'Remifentanilo': 20.0, 'Fentanilo': 10.0, 'Ketamina': 1000.0}.get(farmaco, 10.0)
        _dil_eff = float(datos.dilucion_ug_ml if datos.dilucion_ug_ml is not None else _dil_def)
        _cmg = _cum_ug / 1000.0
        _cml = _cum_ug / max(_dil_eff, 1e-9)
        dosis_acum_mg = np.round(_cmg, 4).tolist()
        dosis_acum_ml = np.round(_cml, 4).tolist()
        dosis_total_mg = round(float(_cmg[-1]), 4) if len(_cmg) else 0.0
        dosis_total_ml = round(float(_cml[-1]), 4) if len(_cml) else 0.0

    resp = {
        "tiempo_minutos": np.round(t_sim, 2).tolist(),
        "cp": np.round(Cp, 3).tolist(),
        "ce": np.round(Ce, 3).tolist(),
        "alertas_clinicas": {
            "torax_lenoso": torax_lenoso.tolist(),
            "depresion_respiratoria": depresion_resp.tolist(),
            "apnea": apnea.tolist(),
        },
        "farmacodinamia_pd": pd_arrays,
        "isobolas_interaccion": isobolas_clasicas,
        "grafico_dinamico_iso": grafico_dinamico_iso,
        "superficie_3d": superficie_3d,
    }
    if insev_arr is not None:
        resp["insev"] = np.round(insev_arr, 3).tolist()
    if mac_arr is not None:
        resp["mac"] = np.round(mac_arr, 3).tolist()
    if pbpk_info is not None:
        resp["pbpk_info"] = pbpk_info
    if proyeccion_stop is not None:
        resp["proyeccion_stop"] = proyeccion_stop
    if dosis_acum_mg is not None:
        resp["dosis_acum_mg"] = dosis_acum_mg
        resp["dosis_acum_ml"] = dosis_acum_ml
        resp["dosis_total_mg"] = dosis_total_mg
        resp["dosis_total_ml"] = dosis_total_ml
    return resp


# =====================================================================
# 4. ENDPOINT MULTI-FÁRMACO (2 O MÁS FÁRMACOS + pEEG / NSRI)
# =====================================================================
@app.post("/simular-multi")
def calcular_simulacion_multi(datos: PeticionSimulacionMulti) -> Dict[str, Any]:
    cfg_dict = {
        k: {
            "modelo_pk": v.modelo_pk,
            "ke0_tpeak": v.ke0_tpeak,
            "eventos": [_to_dict(e) for e in v.eventos],
            "dilucion_ug_ml": v.dilucion_ug_ml,
        }
        for k, v in datos.farmacos.items()
    }
    return simular_multi_api(
        peso=datos.peso_kg,
        altura=datos.altura_cm,
        sexo=datos.sexo,
        edad=datos.edad_anos,
        farmacos_config=cfg_dict,
        interaccion=datos.interaccion or "Ninguno",
        minutos_simulacion=datos.minutos_simulacion,
        t_eval_min=datos.t_eval_min,
    )


# =====================================================================
# 5. ENDPOINT LABORATORIO DIMENSIONAL (2D–5D)
# =====================================================================
@app.post("/laboratorio")
def calcular_laboratorio(datos: PeticionLaboratorio) -> Dict[str, Any]:
    if datos.farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {datos.farmaco}")

    modelo_pk_norm = datos.modelo_pk
    _c50_defaults = {
        "Sevoflurano": 1.8,
        "Isoflurano": 1.17,
        "Desflurano": 6.6,
        "Propofol": 1.68,
    }
    c50_default = _c50_defaults.get(datos.farmaco, 1.0)
    pd_model_norm = datos.pd_model
    iso_model_norm = datos.iso_model
    salidas_norm = list(datos.salidas)
    item = {
        "label": modelo_pk_norm,
        "tag": "",
        "farmaco": datos.farmaco,
        "modelo_pk": modelo_pk_norm,
        "ke0_str": datos.ke0_str,
        "pd_model": pd_model_norm,
        "iso_model": iso_model_norm,
        "c50": datos.c50 if datos.c50 is not None else c50_default,
        "eventos": datos.eventos,
        "dilucion": datos.dilucion,
        "peso": datos.peso_kg,
        "altura": datos.altura_cm,
        "edad": datos.edad_anos,
        "sexo": datos.sexo,
        "t_stop": datos.t_stop,
    }
    ejes_lista = [(e["nombre"], np.asarray(e["valores"], dtype=float)) for e in datos.ejes]
    res = evaluar_escenario(
        item, ejes_lista, salidas_norm, datos.t_sim_default,
        co_fijo=datos.co_fijo, eeg_sel=datos.eeg_sel, umbral_ce=datos.umbral_ce,
        align_stop=datos.align_stop, norm_stop=datos.norm_stop,
    )
    if res is None:
        return {"error": "No hay eventos activos para simular."}
    if "_error" in res:
        raise HTTPException(status_code=400, detail=res["_error"])

    out_json = {}
    for k_req in salidas_norm:
        if k_req in res:
            out_json[k_req] = _clean_nd(res[k_req], decimals=4)
    return {
        "salidas": out_json,
        "unidad_iso": res.get("_unit", ""),
    }


# =====================================================================
# 6. MODELOS PYDANTIC Y ENDPOINTS TCI 1F, iTCI 2F/3F, DINÁMICO, STOP Y CONSULTA (v3.0.0)
# =====================================================================
class EscalonesTCI(BaseModel):
    ini_min: float
    fin_min: float
    valor: float


class PeticionTCI1F(BaseModel):
    farmaco: str
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    modelo_pk: str
    ke0_tpeak: str
    modo_objetivo: str = "concentracion"   # "concentracion" | "efecto"
    diana_conc: str = "Ce"                 # "Ce" | "Cp" | "et"
    objetivo_valor: float = 3.0
    modelo_pd: Optional[str] = None
    t_objetivo_min: Optional[float] = None
    dilucion_ug_ml: Optional[float] = None
    unidad: Optional[str] = None
    sobretiro_cp_pct: float = 50.0
    max_tasa: Optional[float] = None
    flujo_max_ml_h: float = 1200.0
    fr_rpm: float = 12.0
    vt_ml: float = 500.0
    fgf_ind: float = 8.0
    fgf_mant: float = 2.0
    usar_mant: bool = False
    objetivo_mant: Optional[float] = None
    t_inicio_mant: float = 15.0
    t_transicion_mant: float = 5.0
    usar_educcion: bool = False
    t_educcion_min: float = 60.0
    dial_educ: float = 0.0
    fgf_educ: float = 12.0
    horizonte_min: float = 1440.0
    t_consulta_min: Optional[float] = None
    ke0_sec_tpeak: Optional[str] = None
    ce_sec_max: Optional[float] = None
    max_pasos: int = 8


class PeticionTCI1FDinamico(BaseModel):
    farmaco: str
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    modelo_pk: str
    ke0_tpeak: str
    t_actual_min: float
    infusiones_previas: List[EscalonesTCI] = Field(default_factory=list)
    nuevo_objetivo_valor: float
    modo_objetivo: str = "concentracion"
    diana_conc: str = "Ce"
    modelo_pd: Optional[str] = None
    t_transicion_min: Optional[float] = None
    retraso_aplicacion_s: float = 10.0
    dilucion_ug_ml: Optional[float] = None
    unidad: Optional[str] = None
    sobretiro_cp_pct: float = 50.0
    max_tasa: Optional[float] = None
    flujo_max_ml_h: float = 1200.0
    fr_rpm: float = 12.0
    vt_ml: float = 500.0
    fgf_ind: float = 8.0
    fgf_mant: float = 2.0
    horizonte_min: float = 1440.0
    max_pasos: int = 8


class PeticionTCI1FStop(BaseModel):
    farmaco: str
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    modelo_pk: str
    ke0_tpeak: str
    t_stop_min: float
    infusiones_previas: List[EscalonesTCI] = Field(default_factory=list)
    modelo_pd: Optional[str] = None
    dilucion_ug_ml: Optional[float] = None
    unidad: Optional[str] = None
    dial_educ: float = 0.0
    fgf_educ: float = 12.0
    fr_rpm: float = 12.0
    vt_ml: float = 500.0
    ventana_washout_min: float = 60.0


class PeticionITCI2F(BaseModel):
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    farmaco_x: str
    farmaco_y: str
    cfg_x: Dict[str, Any] = Field(default_factory=dict)
    cfg_y: Dict[str, Any] = Field(default_factory=dict)
    modo_objetivo: str = "efecto"          # "efecto" | "concentracion"
    modelo_ind: Optional[str] = None
    meta_ind: float = 95.0
    balance_y_pct: float = 50.0
    ce_obj_x: Optional[float] = None
    ce_obj_y: Optional[float] = None
    t_objetivo_min: Optional[float] = None
    opt_coagente: bool = True
    mantener_efecto_transicion: bool = False
    usar_mant: bool = False
    modelo_mant: Optional[str] = None
    meta_mant: float = 50.0
    balance_mant_pct: float = 50.0
    ce_mant_x: Optional[float] = None
    ce_mant_y: Optional[float] = None
    t_inicio_mant: float = 15.0
    t_transicion_mant: float = 5.0
    usar_educcion: bool = False
    t_educcion_min: float = 60.0
    modelo_desp: Optional[str] = None
    estrategia_stop: Optional[str] = None
    ce_extub_titulado: Optional[float] = None
    dial_educ: float = 0.0
    fgf_educ: float = 12.0
    horizonte_min: float = 1440.0
    t_consulta_min: Optional[float] = None


class PeticionITCI3F(BaseModel):
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    farmacos: List[str]
    configs: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    modo_objetivo: str = "efecto"
    modelo_ind: Optional[str] = None
    meta_ind: float = 95.0
    pct_opioide: float = 50.0
    ce_fondo: Optional[float] = None
    ce_objetivos: Optional[Dict[str, float]] = None
    t_objetivo_min: float = 5.0
    usar_educcion: bool = False
    t_educcion_min: float = 60.0
    modelo_desp: Optional[str] = None
    dial_educ: float = 0.0
    fgf_educ: float = 12.0
    horizonte_min: float = 1440.0
    t_consulta_min: Optional[float] = None


class PeticionITCIDinamico(BaseModel):
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    farmacos: List[str]
    configs: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    t_actual_min: float
    infusiones_previas: Dict[str, List[EscalonesTCI]] = Field(default_factory=dict)
    modo_objetivo: str = "efecto"
    modelo_nuevo: Optional[str] = None
    meta_nueva: float = 95.0
    balance_y_pct: float = 50.0
    ce_nuevos: Optional[Dict[str, float]] = None
    t_transicion_min: float = 5.0
    retraso_aplicacion_s: float = 10.0
    opt_coagente: bool = True
    mantener_efecto_transicion: bool = False
    horizonte_min: float = 1440.0


class PeticionITCIStop(BaseModel):
    peso_kg: float = 70.0
    altura_cm: float = 170.0
    sexo: str = "Masculino"
    edad_anos: float = 40.0
    farmacos: List[str]
    configs: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    t_stop_min: float
    infusiones_previas: Dict[str, List[EscalonesTCI]] = Field(default_factory=dict)
    modelo_ind: Optional[str] = None
    modelo_desp: Optional[str] = None
    estrategia_stop: Optional[str] = None
    ce_extub_titulado: Optional[float] = None
    dial_educ: float = 0.0
    fgf_educ: float = 12.0


class PeticionConsulta(BaseModel):
    tiempo: List[float]
    t_consulta_min: float
    series: Dict[str, List[Optional[float]]] = Field(default_factory=dict)


@app.post("/tci/1f/tiempos")
def endpoint_tci_1f_tiempos(datos: PeticionTCI1F) -> Dict[str, Any]:
    if datos.farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {datos.farmaco}")
    try:
        return calcular_tiempos_tci_1f_api(
            farmaco=datos.farmaco,
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            modelo_pk=datos.modelo_pk, ke0_tpeak=datos.ke0_tpeak,
            modo_objetivo=datos.modo_objetivo, diana_conc=datos.diana_conc,
            objetivo_valor=datos.objetivo_valor, modelo_pd=datos.modelo_pd,
            t_objetivo_min=datos.t_objetivo_min, dilucion_ug_ml=datos.dilucion_ug_ml,
            unidad=datos.unidad, sobretiro_cp_pct=datos.sobretiro_cp_pct,
            max_tasa=datos.max_tasa, flujo_max_ml_h=datos.flujo_max_ml_h,
            fr_rpm=datos.fr_rpm, vt_ml=datos.vt_ml, fgf_ind=datos.fgf_ind, fgf_mant=datos.fgf_mant,
            usar_mant=datos.usar_mant, objetivo_mant=datos.objetivo_mant,
            t_inicio_mant=datos.t_inicio_mant,
            ke0_sec_tpeak=datos.ke0_sec_tpeak, ce_sec_max=datos.ce_sec_max,
            max_pasos=datos.max_pasos,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/tci/1f")
def endpoint_tci_1f(datos: PeticionTCI1F) -> Dict[str, Any]:
    if datos.farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {datos.farmaco}")
    try:
        return simular_tci_1f_api(
            farmaco=datos.farmaco,
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            modelo_pk=datos.modelo_pk, ke0_tpeak=datos.ke0_tpeak,
            modo_objetivo=datos.modo_objetivo, diana_conc=datos.diana_conc,
            objetivo_valor=datos.objetivo_valor, modelo_pd=datos.modelo_pd,
            t_objetivo_min=datos.t_objetivo_min, dilucion_ug_ml=datos.dilucion_ug_ml,
            unidad=datos.unidad, sobretiro_cp_pct=datos.sobretiro_cp_pct,
            max_tasa=datos.max_tasa, flujo_max_ml_h=datos.flujo_max_ml_h,
            fr_rpm=datos.fr_rpm, vt_ml=datos.vt_ml, fgf_ind=datos.fgf_ind, fgf_mant=datos.fgf_mant,
            usar_mant=datos.usar_mant, objetivo_mant=datos.objetivo_mant,
            t_inicio_mant=datos.t_inicio_mant, t_transicion_mant=datos.t_transicion_mant,
            usar_educcion=datos.usar_educcion, t_educcion_min=datos.t_educcion_min,
            dial_educ=datos.dial_educ, fgf_educ=datos.fgf_educ,
            horizonte_min=datos.horizonte_min, t_consulta_min=datos.t_consulta_min,
            ke0_sec_tpeak=datos.ke0_sec_tpeak, ce_sec_max=datos.ce_sec_max,
            max_pasos=datos.max_pasos,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/tci/1f/dinamico")
def endpoint_tci_1f_dinamico(datos: PeticionTCI1FDinamico) -> Dict[str, Any]:
    if datos.farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {datos.farmaco}")
    try:
        infs = [(e.ini_min, e.fin_min, e.valor) for e in datos.infusiones_previas]
        return replanificar_tci_1f_dinamico_api(
            farmaco=datos.farmaco,
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            modelo_pk=datos.modelo_pk, ke0_tpeak=datos.ke0_tpeak,
            t_actual_min=datos.t_actual_min, infusiones_previas=infs,
            nuevo_objetivo_valor=datos.nuevo_objetivo_valor,
            modo_objetivo=datos.modo_objetivo, diana_conc=datos.diana_conc,
            modelo_pd=datos.modelo_pd, t_transicion_min=datos.t_transicion_min,
            retraso_aplicacion_s=datos.retraso_aplicacion_s,
            dilucion_ug_ml=datos.dilucion_ug_ml, unidad=datos.unidad,
            sobretiro_cp_pct=datos.sobretiro_cp_pct, max_tasa=datos.max_tasa,
            flujo_max_ml_h=datos.flujo_max_ml_h, fr_rpm=datos.fr_rpm, vt_ml=datos.vt_ml,
            fgf_ind=datos.fgf_ind, fgf_mant=datos.fgf_mant, horizonte_min=datos.horizonte_min,
            max_pasos=datos.max_pasos,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/tci/1f/stop")
def endpoint_tci_1f_stop(datos: PeticionTCI1FStop) -> Dict[str, Any]:
    if datos.farmaco not in CATALOGO_FARMACOS:
        raise HTTPException(status_code=400, detail=f"Fármaco no soportado: {datos.farmaco}")
    try:
        infs = [(e.ini_min, e.fin_min, e.valor) for e in datos.infusiones_previas]
        return simular_tci_1f_stop_api(
            farmaco=datos.farmaco,
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            modelo_pk=datos.modelo_pk, ke0_tpeak=datos.ke0_tpeak,
            t_stop_min=datos.t_stop_min, infusiones_previas=infs,
            modelo_pd=datos.modelo_pd, dilucion_ug_ml=datos.dilucion_ug_ml,
            unidad=datos.unidad, dial_educ=datos.dial_educ, fgf_educ=datos.fgf_educ,
            fr_rpm=datos.fr_rpm, vt_ml=datos.vt_ml, ventana_washout_min=datos.ventana_washout_min,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/itci/2f")
def endpoint_itci_2f(datos: PeticionITCI2F) -> Dict[str, Any]:
    try:
        return simular_itci_2f_api(
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            farmaco_x=datos.farmaco_x, farmaco_y=datos.farmaco_y,
            cfg_x=datos.cfg_x, cfg_y=datos.cfg_y,
            modo_objetivo=datos.modo_objetivo, modelo_ind=datos.modelo_ind,
            meta_ind=datos.meta_ind, balance_y_pct=datos.balance_y_pct,
            ce_obj_x=datos.ce_obj_x, ce_obj_y=datos.ce_obj_y,
            t_objetivo_min=datos.t_objetivo_min, opt_coagente=datos.opt_coagente,
            mantener_efecto_transicion=datos.mantener_efecto_transicion,
            usar_mant=datos.usar_mant, modelo_mant=datos.modelo_mant,
            meta_mant=datos.meta_mant, balance_mant_pct=datos.balance_mant_pct,
            ce_mant_x=datos.ce_mant_x, ce_mant_y=datos.ce_mant_y,
            t_inicio_mant=datos.t_inicio_mant, t_transicion_mant=datos.t_transicion_mant,
            usar_educcion=datos.usar_educcion, t_educcion_min=datos.t_educcion_min,
            modelo_desp=datos.modelo_desp, estrategia_stop=datos.estrategia_stop,
            ce_extub_titulado=datos.ce_extub_titulado,
            dial_educ=datos.dial_educ, fgf_educ=datos.fgf_educ,
            horizonte_min=datos.horizonte_min, t_consulta_min=datos.t_consulta_min,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/itci/3f")
def endpoint_itci_3f(datos: PeticionITCI3F) -> Dict[str, Any]:
    try:
        return simular_itci_3f_api(
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            farmacos=datos.farmacos, configs=datos.configs,
            modo_objetivo=datos.modo_objetivo, modelo_ind=datos.modelo_ind,
            meta_ind=datos.meta_ind, pct_opioide=datos.pct_opioide,
            ce_fondo=datos.ce_fondo, ce_objetivos=datos.ce_objetivos,
            t_objetivo_min=datos.t_objetivo_min,
            usar_educcion=datos.usar_educcion, t_educcion_min=datos.t_educcion_min,
            modelo_desp=datos.modelo_desp, dial_educ=datos.dial_educ, fgf_educ=datos.fgf_educ,
            horizonte_min=datos.horizonte_min, t_consulta_min=datos.t_consulta_min,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/itci/dinamico")
def endpoint_itci_dinamico(datos: PeticionITCIDinamico) -> Dict[str, Any]:
    try:
        infs = {k: [(e.ini_min, e.fin_min, e.valor) for e in v] for k, v in datos.infusiones_previas.items()}
        return replanificar_itci_dinamico_api(
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            farmacos=datos.farmacos, configs=datos.configs,
            t_actual_min=datos.t_actual_min, infusiones_previas=infs,
            modo_objetivo=datos.modo_objetivo, modelo_nuevo=datos.modelo_nuevo,
            meta_nueva=datos.meta_nueva, balance_y_pct=datos.balance_y_pct,
            ce_nuevos=datos.ce_nuevos, t_transicion_min=datos.t_transicion_min,
            retraso_aplicacion_s=datos.retraso_aplicacion_s,
            opt_coagente=datos.opt_coagente,
            mantener_efecto_transicion=datos.mantener_efecto_transicion,
            horizonte_min=datos.horizonte_min,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/itci/stop")
def endpoint_itci_stop(datos: PeticionITCIStop) -> Dict[str, Any]:
    try:
        infs = {k: [(e.ini_min, e.fin_min, e.valor) for e in v] for k, v in datos.infusiones_previas.items()}
        return simular_itci_stop_api(
            peso=datos.peso_kg, altura=datos.altura_cm, sexo=datos.sexo, edad=datos.edad_anos,
            farmacos=datos.farmacos, configs=datos.configs,
            t_stop_min=datos.t_stop_min, infusiones_previas=infs,
            modelo_ind=datos.modelo_ind, modelo_desp=datos.modelo_desp,
            estrategia_stop=datos.estrategia_stop, ce_extub_titulado=datos.ce_extub_titulado,
            dial_educ=datos.dial_educ, fgf_educ=datos.fgf_educ,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/consulta")
def endpoint_consulta(datos: PeticionConsulta) -> Dict[str, Any]:
    """Interpola cualquier conjunto de curvas (Cp, Ce, in, et, efecto, dosis_acum_mg, dosis_acum_ml) en t_consulta_min."""
    if not datos.tiempo:
        raise HTTPException(status_code=400, detail="La serie 'tiempo' no puede estar vacía.")
    t_arr = np.asarray(datos.tiempo, dtype=float)
    tc = float(np.clip(datos.t_consulta_min, float(t_arr[0]), float(t_arr[-1])))
    valores: Dict[str, Optional[float]] = {}
    for nombre, arr in datos.series.items():
        if not arr or len(arr) != len(t_arr):
            valores[nombre] = None
            continue
        y = np.array([np.nan if v is None else float(v) for v in arr], dtype=float)
        valid = np.isfinite(y)
        if not np.any(valid):
            valores[nombre] = None
        else:
            valores[nombre] = round(float(np.interp(tc, t_arr[valid], y[valid])), 4)
    return {
        "t_consulta_min": round(tc, 3),
        "valores": valores,
    }
