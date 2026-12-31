"""TIVA Flow Backend v3.0.0 — Motor Monofármaco TCI (7 fármacos: 4 IV + 3 inhalatorios).
Objetivo de Concentración (Cp/Ce o et/Ce) y Objetivo de Efecto PD, cuantización ml/h (0.5) sin bolos,
cortes Bellman 1D (min_dur = 3.0 min), t_mín/t_ópt (peso 0.65), modo Estático (3 fases),
Dinámico (+10 s), STOP/Educción y Dosis Acumulada (mg / mL).
Fuente única de verdad: llaves 100 % canónicas del notebook de Jupyter (sin alias legacy).
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any

from catalogos import (
    CATALOGO_FARMACOS,
    PD_CONFIG,
    INHAL_PBPK_CONSTANTES,
    SEVO_PBPK_CONSTANTES,
    es_inhalatorio,
    calcular_mac_inhalatorio_mapleson,
)
from farmaco_math import clean_arr, get_pk_params
from motor_1f import evaluar_modelo_pd
from motor_itci import (
    Paciente,
    ModeloPK,
    ModeloGasPK,
    T_MAX_SIM_MIN,
    construir_pk_farmaco,
    calcular_dosis_acum_clin,
    _serializar_infusiones_clin,
    _max_tasa_abs_y_motivo_multi,
    _simular_ce_sec_desde_cp,
    _disenar_infusiones_causales,
    _disenar_infusiones_fase2_causales,
    _evaluar_costo_estabilidad_iv,
    _evaluar_costo_estabilidad_gas,
    _factor_unidad_iv,
    _diseno_fac_paso_iv,
    _tasa_max_interna_iv,
    filtrar_infusiones_hasta,
    redondear_paso,
)

_TCI_MONO_DEFAULTS = {
    'Propofol':     {'uni_c': 'µg/mL', 'c_def': 3.5,   'c_f2': 2.5,   'c_min': 0.2,  'c_max': 15.0,   'c_step': 0.1,  't_ind': 3.0, 'flujo_max': 600.0},
    'Remifentanilo':{'uni_c': 'ng/mL', 'c_def': 4.0,   'c_f2': 2.5,   'c_min': 0.2,  'c_max': 20.0,   'c_step': 0.1,  't_ind': 3.0, 'flujo_max': 600.0},
    'Fentanilo':    {'uni_c': 'ng/mL', 'c_def': 2.5,   'c_f2': 1.5,   'c_min': 0.1,  'c_max': 15.0,   'c_step': 0.1,  't_ind': 4.0, 'flujo_max': 600.0},
    'Ketamina':     {'uni_c': 'ng/mL', 'c_def': 300.0, 'c_f2': 150.0, 'c_min': 10.0, 'c_max': 3000.0, 'c_step': 10.0, 't_ind': 4.0, 'flujo_max': 600.0},
    'Sevoflurano':  {'uni_c': '%',     'c_def': 2.0,   'c_f2': 1.5,   'c_min': 0.1,  'c_max': 6.0,    'c_step': 0.1,  't_ind': 4.0, 'flujo_max': 8.0},
    'Isoflurano':   {'uni_c': '%',     'c_def': 1.2,   'c_f2': 0.9,   'c_min': 0.1,  'c_max': 4.0,    'c_step': 0.1,  't_ind': 4.5, 'flujo_max': 5.0},
    'Desflurano':   {'uni_c': '%',     'c_def': 6.0,   'c_f2': 4.5,   'c_min': 0.5,  'c_max': 14.0,   'c_step': 0.2,  't_ind': 3.5, 'flujo_max': 18.0},
}

_TCI_MONO_UNIDADES_BOMBA = {
    'Propofol':      ['mg/kg/h', 'mg/min', 'ml/h', 'gotas/min', 'microgotas/min'],
    'Remifentanilo': ['ug/min', 'ug/kg/min', 'ml/h', 'gotas/min', 'microgotas/min'],
    'Fentanilo':     ['ug/min', 'ug/kg/h', 'ml/h', 'gotas/min', 'microgotas/min'],
    'Ketamina':      ['mg/min', 'mg/kg/h', 'ml/h', 'gotas/min', 'microgotas/min'],
}
_TCI_MONO_UNIDAD_DEF = {
    'Propofol':      'ml/h',
    'Remifentanilo': 'ml/h',
    'Fentanilo':     'ml/h',
    'Ketamina':      'ml/h',
}

_TCI_MONO_LIMITES_CARGA = {
    'Propofol':      ('Tope máx carga (mg/kg/h):',   40.0,  6.0, 60.0, 1.0),
    'Remifentanilo': ('Tope máx carga (ug/kg/min):',  0.80, 0.15, 1.50, 0.05),
    'Fentanilo':     ('Tope máx carga (ug/kg/h):',   30.0,  1.0, 60.0, 1.0),
    'Ketamina':      ('Tope máx carga (mg/kg/h):',   15.0,  0.5, 30.0, 0.5),
    'Sevoflurano':   ('Tope máx dial (% Vol):',       6.0,  1.0,  8.0, 0.5),
    'Isoflurano':    ('Tope máx dial (% Vol):',       4.0,  0.5,  5.0, 0.5),
    'Desflurano':    ('Tope máx dial (% Vol):',      14.0,  2.0, 18.0, 0.5),
}


def _mapear_unidad_tci_a_slot_1f(farmaco: str, uni_tci: str) -> str:
    if uni_tci == 'mL/h (segun dilucion)':
        return 'ml/h'
    cat = CATALOGO_FARMACOS.get(farmaco, {})
    inf_opts = cat.get('unidades_infusion', ['ml/h'])
    if uni_tci in inf_opts:
        return uni_tci
    return 'ml/h'


def _rango_pd_monofarmaco(nombre_pd: str, farmaco: str, edad: float) -> dict:
    """Inspecciona el modelo PD 1F sobre una malla de Ce para obtener su rango fisiologico y sugerencia."""
    meta = _TCI_MONO_DEFAULTS.get(farmaco, _TCI_MONO_DEFAULTS['Propofol'])
    ce_max_grid = float(meta['c_max']) * 1.5
    grid = np.linspace(0.0, ce_max_grid, 800)
    vals = np.asarray(evaluar_modelo_pd(nombre_pd, farmaco, grid, grid, float(edad)), dtype=float)
    mask = np.isfinite(vals)
    if not np.any(mask):
        return {'valido': False, 'y_min': 0.0, 'y_max': 100.0, 'y0': 0.0, 'y_def': 50.0, 'step': 1.0, 'ce_max': ce_max_grid}
    v_ok = vals[mask]
    y0 = float(v_ok[0])
    y_min = float(np.min(v_ok))
    y_max = float(np.max(v_ok))
    span = max(1e-6, y_max - y_min)
    step = 0.5 if span <= 30.0 else (1.0 if span <= 150.0 else round(span / 100.0, 1))
    if step <= 0:
        step = 0.1
    # Sugerencia clinica sensible
    nm_l = str(nombre_pd or '').lower()
    if 'bis' in nm_l or 'narcotrend' in nm_l or 'psi' in nm_l:
        y_def = float(np.clip(50.0, y_min + 0.05 * span, y_max - 0.05 * span))
    elif 'probabilidad' in nm_l or 'tolerar' in nm_l:
        y_def = float(np.clip(90.0 if y0 < 50.0 else 10.0, y_min + 0.05 * span, y_max - 0.05 * span))
    elif 'borde espectral' in nm_l or 'sef' in nm_l:
        y_def = float(np.clip(12.0, y_min + 0.05 * span, y_max - 0.05 * span))
    elif 'nol' in nm_l:
        y_def = float(np.clip(15.0, y_min + 0.05 * span, y_max - 0.05 * span))
    else:
        y_def = round(y_min + 0.5 * span, 2)
    usa_cp = (farmaco == 'Ketamina' and ('Abuhelwa' in str(nombre_pd) or 'Schüttler 1987' in str(nombre_pd)))
    return {
        'valido': True,
        'y_min': round(y_min, 3),
        'y_max': round(y_max, 3),
        'y0': y0,
        'y_def': round(y_def, 2),
        'step': step,
        'ce_max': ce_max_grid,
        'usa_cp': usa_cp,
    }


def _invertir_pd_1f_biseccion(nombre_pd: str, farmaco: str, y_objetivo: float, edad: float) -> Tuple[Optional[float], str]:
    """
    Invierte `evaluar_modelo_pd(nombre_pd, farmaco, c, c, edad) == y_objetivo` mediante
    busqueda del primer cruce (concentracion clinica mas baja) + 45 pasos de biseccion.
    """
    info = _rango_pd_monofarmaco(nombre_pd, farmaco, edad)
    if not info['valido']:
        return None, 'El modelo PD seleccionado no produjo valores numericos validos.'
    ce_max = info['ce_max']
    grid = np.linspace(0.0, ce_max, 1200)
    vals = np.asarray(evaluar_modelo_pd(nombre_pd, farmaco, grid, grid, float(edad)), dtype=float)
    diffs = vals - float(y_objetivo)
    valid = np.isfinite(diffs)
    if not np.any(valid):
        return None, 'No se pudo evaluar el modelo PD.'
    idx_bracket = None
    for i in range(len(grid) - 1):
        if valid[i] and valid[i + 1]:
            if diffs[i] == 0.0:
                return float(grid[i]), ''
            if diffs[i] * diffs[i + 1] <= 0.0:
                idx_bracket = i
                break
    if idx_bracket is None:
        return None, (
            f"Objetivo PD ({y_objetivo:.2f}) fuera del rango alcanzable del modelo "
            f"[{info['y_min']:.2f}, {info['y_max']:.2f}] para Ce <= {ce_max:.1f}."
        )
    lo = float(grid[idx_bracket])
    hi = float(grid[idx_bracket + 1])
    f_lo = float(diffs[idx_bracket])
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        val_m = float(np.asarray(evaluar_modelo_pd(nombre_pd, farmaco, mid, mid, float(edad))).flat[0])
        f_m = val_m - float(y_objetivo)
        if abs(f_m) < 1e-7 or (hi - lo) < 1e-6:
            return mid, ''
        if f_lo * f_m <= 0.0:
            hi = mid
        else:
            lo = mid
            f_lo = f_m
    return 0.5 * (lo + hi), ''


def _simular_estado_final_tci_1f(pk_obj, escalones: List[Tuple[float, float, float]], t_hasta: float, dt: float = 0.1) -> np.ndarray:
    """Integra exactamente el estado interno de ModeloPK o ModeloGasPK hasta t_hasta para empalmar Fase 2."""
    n = int(round(max(0.0, float(t_hasta)) / dt))
    if getattr(pk_obj, 'es_gas', False):
        x = pk_obj.estado_inicial()
        t_cur = 0.0
        for _ in range(n):
            u_act = 0.0
            for ini, fin, tasa in escalones:
                if ini <= t_cur + 1e-9 < fin:
                    u_act = tasa
                    break
            x = pk_obj.paso_exacto(x, u_act, dt, t_actual=t_cur)
            t_cur += dt
        return x
    Ad, Bd = pk_obj.discretizar(dt)
    x = np.zeros(4, dtype=float)
    t_cur = 0.0
    for _ in range(n):
        u_act = 0.0
        for ini, fin, tasa in escalones:
            if ini <= t_cur + 1e-9 < fin:
                u_act = tasa
                break
        x = Ad @ x + Bd * u_act
        t_cur += dt
    return x


def _cortar_escalones_en_tiempo(escalones: List[Tuple[float, float, float]], t_corte: float) -> List[Tuple[float, float, float]]:
    out = []
    for ini, fin, tasa in escalones:
        if ini >= t_corte - 1e-6:
            continue
        out.append((float(ini), float(min(fin, t_corte)), float(tasa)))
    return out



def _calcular_t_min_alcanzable_1f(
    pk_ctrl,
    es_gas: bool,
    es_pbpk: bool,
    modo_plasma: bool,
    c_obj: float,
    sobretiro_pct: float,
    max_tasa_abs: float,
    motivo_tasa: str = 'Tope carga',
    x_ini: Optional[np.ndarray] = None,
    dt: float = 0.1,
    t_max_busq: float = 30.0,
    cp_max_abs: Optional[float] = None,
    ke0_sec: Optional[float] = None,
    ce_sec_max: Optional[float] = None,
) -> Tuple[float, str, bool]:
    """Calcula el tiempo minimo fisicamente alcanzable (min) desde x_ini hasta c_obj
    coherente con el controlador causal real: respeta Tope max carga, Flujo max bomba,
    Sobretiro Cp/et, Freno sitio efector (Ce <= +5% con inercia) y lavado fisiologico.
    Retorna: (t_min_raw, motivo_str, supero_techo_busq).
    """
    c_obj = max(0.0, float(c_obj))
    n_steps = int(round(t_max_busq / dt))

    # --- 1. Obtener concentracion inicial controlada ---
    if es_gas:
        if es_pbpk:
            x0 = np.zeros(16, dtype=float) if x_ini is None else np.array(x_ini, dtype=float).copy()
            c_ini = float(x0[3] if modo_plasma else x0[7])
        else:
            x0 = np.zeros(2, dtype=float) if x_ini is None else np.array(x_ini, dtype=float).copy()
            c_ini = float(x0[1] if modo_plasma else x0[0])
    else:
        x0 = np.zeros(4, dtype=float) if x_ini is None else np.array(x_ini, dtype=float).copy()
        c_ini = float((x0[0] / pk_ctrl.v1) if modo_plasma else x0[3])

    delta = c_obj - c_ini
    tol = max(1e-3, 0.02 * max(c_obj, c_ini, 1e-3))
    if abs(delta) <= tol:
        return 1.0, 'en objetivo', False

    # --- 2. Descenso (minimo fisico por lavado puro en 0; el optimo sin sobrecaida se calcula aparte) ---
    if delta < 0.0:
        c_meta = c_obj + 0.05 * (c_ini - c_obj)
        x = x0.copy()
        if es_gas:
            if es_pbpk:
                fgf_lav = float(getattr(pk_ctrl, 'fgf_ind_lmin', pk_ctrl.fgf_lmin)) if getattr(pk_ctrl, 'fgf_auto', False) else float(getattr(pk_ctrl, 'fgf_lmin', 1.0))
                E_A, E_b0 = pk_ctrl._pbpk_operadores(0.0, dt, fgf_lmin=fgf_lav)
                for k in range(1, n_steps + 1):
                    x = np.clip(E_A @ x + E_b0, 0.0, None)
                    c_curr = float(x[3] if modo_plasma else x[7])
                    if c_curr <= c_meta:
                        return k * dt, 'descenso fisiológico', False
            else:
                if modo_plasma or pk_ctrl.ke0 <= 1e-6:
                    return 1.0, 'descenso fisiológico', False
                decay = float(np.exp(-pk_ctrl.ke0 * dt))
                c_curr = c_ini
                for k in range(1, n_steps + 1):
                    c_curr *= decay
                    if c_curr <= c_meta:
                        return k * dt, 'descenso fisiológico', False
        else:
            Phi, _ = pk_ctrl.discretizar(dt)
            for k in range(1, n_steps + 1):
                x = Phi @ x
                c_curr = float((x[0] / pk_ctrl.v1) if modo_plasma else x[3])
                if c_curr <= c_meta:
                    return k * dt, 'descenso fisiológico', False
        return t_max_busq, 'descenso fisiológico', True

    # --- 3. Ascenso (coherente con bloque causal + freno de inercia Ce <= +5%) ---
    c_meta = c_ini + 0.95 * delta
    techo = c_obj * (1.0 + max(0.0, float(sobretiro_pct)) / 100.0)
    if (not es_gas) and cp_max_abs is not None and float(cp_max_abs) > 0.0:
        techo = min(techo, float(cp_max_abs))
    usa_mepd_tm = (not es_gas) and (ke0_sec is not None and float(ke0_sec) > 1e-6 and ce_sec_max is not None and float(ce_sec_max) > 0.0)
    techo_ce = c_obj * 1.05

    if es_gas:
        if es_pbpk:
            fgf_use = float(getattr(pk_ctrl, 'fgf_ind_lmin', None) or getattr(pk_ctrl, 'fgf_lmin', 2.0))
            E_A, E_b0 = pk_ctrl._pbpk_operadores(0.0, dt, fgf_lmin=fgf_use)
            _, E_b1 = pk_ctrl._pbpk_operadores(1.0, dt, fgf_lmin=fgf_use)
            dEb = E_b1 - E_b0
            # Precomputo lineal de estado libre (dial=0) y respuesta unitaria (dial=1)
            xf_hist = np.zeros((n_steps + 1, 16), dtype=float)
            xu_hist = np.zeros((n_steps + 1, 16), dtype=float)
            xf_hist[0] = x0
            for k in range(1, n_steps + 1):
                xf_hist[k] = E_A @ xf_hist[k - 1] + E_b0
                xu_hist[k] = E_A @ xu_hist[k - 1] + dEb
            et_f = xf_hist[:, 3]
            et_u = xu_hist[:, 3]
            ce_f = xf_hist[:, 7]
            ce_u = xu_hist[:, 7]
            # Evaluar t_cand en pasos de 0.5 min (min 1.0 min)
            fgf_m = float(getattr(pk_ctrl, 'fgf_lmin', 1.0))
            E_Am, E_bm0 = pk_ctrl._pbpk_operadores(0.0, dt, fgf_lmin=fgf_m)
            _, E_bm1 = pk_ctrl._pbpk_operadores(1.0, dt, fgf_lmin=fgf_m)
            E_bm_mant = E_bm0 + min(max_tasa_abs, c_obj) * (E_bm1 - E_bm0)
            n_iner = max(1, int(round(4.0 / dt)))
            ult_motivo = motivo_tasa
            for t_cand_2 in range(2, int(round(t_max_busq * 2)) + 1):
                t_cand = t_cand_2 * 0.5
                k = min(n_steps, int(round(t_cand / dt)))
                r_tasa = max_tasa_abs
                cap_et = c_obj if modo_plasma else (techo * 1.02)
                mask_u = et_u[1:k + 1] > 1e-9
                r_ov = float(np.min((cap_et - et_f[1:k + 1][mask_u]) / et_u[1:k + 1][mask_u])) if np.any(mask_u) else r_tasa
                r_ov = max(0.0, r_ov)
                r_ce = r_tasa
                if not modo_plasma:
                    mask_cu = ce_u[1:k + 1] > 1e-9
                    if np.any(mask_cu):
                        r_ce = min(r_ce, float(np.min((techo_ce - ce_f[1:k + 1][mask_cu]) / ce_u[1:k + 1][mask_cu])))
                    # Inercia post-bloque
                    xpf = xf_hist[k].copy()
                    xpu = xu_hist[k].copy()
                    for _j in range(n_iner):
                        xpf = E_Am @ xpf + E_bm_mant
                        xpu = E_Am @ xpu
                        if xpu[7] > 1e-9:
                            r_ce = min(r_ce, (techo_ce - float(xpf[7])) / float(xpu[7]))
                    r_ce = max(0.0, r_ce)
                r_adm = float(np.floor(min(r_tasa, r_ov, r_ce) / 0.5 + 1e-9) * 0.5)
                if r_adm <= r_ce + 1e-9 and r_ce < min(r_tasa, r_ov) - 1e-9:
                    ult_motivo = 'Freno Ce +5%'
                elif r_adm <= r_ov + 1e-9 and r_ov < r_tasa - 1e-9:
                    ult_motivo = 'Sobretiro et'
                else:
                    ult_motivo = motivo_tasa
                c_at = float(et_f[k] + r_adm * et_u[k]) if modo_plasma else float(ce_f[k] + r_adm * ce_u[k])
                if c_at >= c_meta:
                    return t_cand, ult_motivo, False
            return t_max_busq, ult_motivo, True
        else:
            et_max = min(max_tasa_abs, c_obj)
            if modo_plasma or pk_ctrl.ke0 <= 1e-6:
                return (1.0, motivo_tasa, False) if et_max >= c_meta else (t_max_busq, motivo_tasa, True)
            if et_max <= c_meta:
                return t_max_busq, 'cinética Ke0 / Dial máx', True
            decay = float(np.exp(-pk_ctrl.ke0 * dt))
            gain = 1.0 - decay
            c_curr = c_ini
            for k in range(1, n_steps + 1):
                c_curr = c_curr * decay + et_max * gain
                if c_curr >= c_meta:
                    return k * dt, 'cinética Ke0', False
            return t_max_busq, 'cinética Ke0', True
    else:
        # IV (ModeloPK): coherente con Carga + Pausa de equilibracion + Freno Ce <= +5%
        Phi, Gamma = pk_ctrl.discretizar(dt)
        es_se = (not modo_plasma) and (pk_ctrl.ke0 < 10.0)
        t_inercia = float(np.clip(2.0 / max(1e-3, pk_ctrl.ke0), 2.0, 12.0)) if es_se else 0.5
        n_iner = max(1, int(round(t_inercia / dt)))
        phi_pows = np.zeros((n_iner, 4, 4), dtype=float)
        P_curr = Phi.copy()
        for j in range(n_iner):
            phi_pows[j] = P_curr
            P_curr = Phi @ P_curr
        phi_row3 = phi_pows[:, 3, :]

        # Precomputo de estado libre x_free[k] y respuesta unitaria continua x_u_cont[k]
        xf_hist = np.zeros((n_steps + 1, 4), dtype=float)
        xu_cont = np.zeros((n_steps + 1, 4), dtype=float)
        xf_hist[0] = x0
        for k in range(1, n_steps + 1):
            xf_hist[k] = Phi @ xf_hist[k - 1]
            xu_cont[k] = Phi @ xu_cont[k - 1] + Gamma

        # Potencias Phi^m para evaluar pausas de equilibracion O(1) desde xu_cont[k_on]
        # Si infundimos 1.0 de 0 a k_on y luego 0 de k_on a k: x_u(k) = Phi^(k - k_on) @ xu_cont[k_on]
        pow_all = np.zeros((n_steps + 1, 4, 4), dtype=float)
        pow_all[0] = np.eye(4, dtype=float)
        for k in range(1, n_steps + 1):
            pow_all[k] = Phi @ pow_all[k - 1]

        cp_f_all = xf_hist[:, 0] / pk_ctrl.v1
        cp_u_cont = xu_cont[:, 0] / pk_ctrl.v1
        ce_f_all = xf_hist[:, 3]
        ce_u_cont = xu_cont[:, 3]

        ult_motivo = motivo_tasa
        t_start_2 = 3 if (es_se and x_ini is None) else 2
        for t_cand_2 in range(t_start_2, int(round(t_max_busq * 2)) + 1):
            t_cand = t_cand_2 * 0.5
            k = min(n_steps, int(round(t_cand / dt)))
            # Probar t_carga en pasos de 0.5 min (o solo t_cand si modo_plasma o x_ini != None)
            if es_se and x_ini is None and t_cand >= 2.0:
                tc_list = [round(m * 0.5, 1) for m in range(2, t_cand_2 + 1)]
            else:
                tc_list = [t_cand]

            best_c_at = -1.0
            best_mot_tc = motivo_tasa
            for tc in tc_list:
                k_on = min(k, max(1, int(round(tc / dt))))
                if k_on == k:
                    x_u_end = xu_cont[k]
                    cp_u_max = float(np.max(cp_u_cont[1:k + 1]))
                    ce_u_max = float(np.max(ce_u_cont[1:k + 1]))
                else:
                    # Pico Cp ocurre al final de k_on; Ce durante pausa alcanza maximo en [k_on..k]
                    cp_u_max = float(np.max(cp_u_cont[1:k_on + 1]))
                    x_u_end = pow_all[k - k_on] @ xu_cont[k_on]
                    ce_u_max = max(float(np.max(ce_u_cont[1:k_on + 1])), float(x_u_end[3]))

                r_tasa = max_tasa_abs
                cap_cp = c_obj if modo_plasma else (techo * 1.02)
                if k_on == k:
                    mask_u = cp_u_cont[1:k + 1] > 1e-12
                    r_ov = float(np.min((cap_cp - cp_f_all[1:k + 1][mask_u]) / cp_u_cont[1:k + 1][mask_u])) if np.any(mask_u) else r_tasa
                else:
                    mask_u = cp_u_cont[1:k_on + 1] > 1e-12
                    r_ov = float(np.min((cap_cp - cp_f_all[1:k_on + 1][mask_u]) / cp_u_cont[1:k_on + 1][mask_u])) if np.any(mask_u) else r_tasa
                r_ov = max(0.0, r_ov)

                r_ce = r_tasa
                if es_se:
                    if ce_u_max > 1e-12:
                        r_ce = min(r_ce, (techo_ce - float(ce_f_all[k])) / ce_u_max)
                    ce_post_f = phi_row3 @ xf_hist[k]
                    ce_post_u = phi_row3 @ x_u_end
                    mask_pu = ce_post_u > 1e-12
                    if np.any(mask_pu):
                        r_ce = min(r_ce, float(np.min((techo_ce - ce_post_f[mask_pu]) / ce_post_u[mask_pu])))
                    r_ce = max(0.0, r_ce)

                r_mepd = r_tasa
                if usa_mepd_tm:
                    cp_u_seg = cp_u_cont[1:k_on + 1]
                    cs_u_seg = _simular_ce_sec_desde_cp(cp_u_seg, float(ke0_sec), dt, 0.0)
                    cs_f_seg = _simular_ce_sec_desde_cp(cp_f_all[1:k_on + 1], float(ke0_sec), dt, min(float(ce_sec_max), float(x0[0] / pk_ctrl.v1)))
                    m_cs = cs_u_seg > 1e-12
                    if np.any(m_cs):
                        r_mepd = max(0.0, float(np.min((float(ce_sec_max) * 1.01 - cs_f_seg[m_cs]) / cs_u_seg[m_cs])))
                r_adm = min(r_tasa, r_ov, r_ce, r_mepd)
                c_at = float(cp_f_all[k] + r_adm * (x_u_end[0] / pk_ctrl.v1)) if modo_plasma else float(ce_f_all[k] + r_adm * x_u_end[3])
                # Evitar soluciones donde Cp al llegar cae muy por debajo de Ce* (generaria valle)
                if es_se and x_ini is None:
                    cp_at = float(cp_f_all[k] + r_adm * (x_u_end[0] / pk_ctrl.v1))
                    if cp_at < 0.85 * c_obj and tc < t_cand - 1e-6:
                        continue
                if c_at > best_c_at:
                    best_c_at = c_at
                    if es_se and r_ce < min(r_tasa, r_ov) - 1e-9:
                        best_mot_tc = 'Freno Ce +5%'
                    elif usa_mepd_tm and r_mepd < min(r_tasa, r_ov, r_ce) - 1e-9:
                        best_mot_tc = 'Techo 2° efecto'
                    elif es_se and r_ov < r_tasa - 1e-9:
                        best_mot_tc = ('Tope Cp máx' if (cp_max_abs is not None and float(cp_max_abs) > 0.0) else ('sin sobretiro Cp' if sobretiro_pct <= 1e-6 else 'Sobretiro Cp'))
                    else:
                        best_mot_tc = motivo_tasa

            ult_motivo = best_mot_tc
            if best_c_at >= c_meta:
                return t_cand, ult_motivo, False
        return t_max_busq, ult_motivo, True




def _calcular_t_opt_estable_1f(
    pk_ctrl,
    es_gas: bool,
    modo_plasma: bool,
    c_obj: float,
    sobretiro_pct: float,
    max_tasa_abs: float,
    fac_dis: float,
    paso_dis: float,
    t_min_raw: float,
    max_pasos: int = 12,
    x_ini=None,
) -> Tuple[float, Optional[float]]:
    """Calcula el tiempo de llegada optimo por defecto (en pasos de 0.5 min) que minimiza el error
    post-llegada y equilibra Cp/et ~= Ce sin retrasar innecesariamente la induccion."""
    t_floor = 2.0 if es_gas else 1.0
    t_step_min = max(t_floor, min(30.0, float(np.ceil(float(t_min_raw) / 0.5 - 1e-9) * 0.5)))
    if modo_plasma or float(c_obj) <= 1e-9 or t_step_min >= 29.5:
        return t_step_min, None
    if x_ini is not None:
        x0_arr = np.asarray(x_ini, dtype=float)
        c_ini = float(pk_ctrl._ce_actual(x0_arr)) if es_gas else float(x0_arr[3])
        if c_ini >= float(c_obj) - 1e-6:
            # Optimo de descenso = tiempo real al 95% usando pausa anticipada sin sobrecaida
            t_opt_desc = t_step_min
            try:
                dt_d = 0.1
                c_meta_d = float(c_obj) + 0.05 * (c_ini - float(c_obj))
                n_lim = int(round(30.0 / dt_d))
                if es_gas and getattr(pk_ctrl, 'es_pbpk', False):
                    fgf_lav = float(getattr(pk_ctrl, 'fgf_ind_lmin', pk_ctrl.fgf_lmin)) if getattr(pk_ctrl, 'fgf_auto', False) else float(getattr(pk_ctrl, 'fgf_lmin', 1.0))
                    pasos_p, x_p = pk_ctrl.calcular_pausa_tci_anticipada(
                        y_ini=x0_arr, ce_obj_bajo=float(c_obj), val_max=8.0,
                        max_pausa_min=30.0, dt=dt_d, fgf_lav_lmin=fgf_lav
                    )
                    if float(x_p[7]) <= c_meta_d:
                        t_anti_raw = pasos_p * dt_d
                    else:
                        fgf_sost = float(np.clip(2.0, getattr(pk_ctrl, 'fgf_min_lmin', 0.5), getattr(pk_ctrl, 'fgf_max_mant_lmin', 4.0))) if getattr(pk_ctrl, 'fgf_auto', False) else float(getattr(pk_ctrl, 'fgf_lmin', 2.0))
                        dial_sost = float(np.clip(max(0.5, np.ceil(float(c_obj) / 0.5 - 1e-9) * 0.5 + 0.5), 0.0, 8.0))
                        _, ce_post, _ = pk_ctrl._propagar_bloque(x_p, dial_sost, max(1, n_lim - pasos_p), dt_d, fgf_lmin=fgf_sost)
                        t_anti_raw = 30.0
                        for j_d in range(len(ce_post)):
                            if float(ce_post[j_d]) <= c_meta_d:
                                t_anti_raw = (pasos_p + j_d + 1) * dt_d
                                break
                    t_opt_desc = max(t_step_min, min(30.0, float(np.ceil(t_anti_raw / 0.5 - 1e-9) * 0.5)))
                elif not es_gas:
                    Phi_d, Gamma_d = pk_ctrl.discretizar(dt_d)
                    pasos_p, x_p = pk_ctrl.calcular_pausa_tci_anticipada(
                        x_ini=x0_arr, ce_obj_bajo=float(c_obj),
                        factor_clin=fac_dis, paso_clin=paso_dis,
                        max_pausa_min=30.0, dt=dt_d
                    )
                    if float(x_p[3]) <= c_meta_d:
                        t_anti_raw = pasos_p * dt_d
                    else:
                        n_lk = int(round(15.0 / dt_d))
                        xu = np.zeros(4, dtype=float)
                        ce_u = np.zeros(n_lk, dtype=float)
                        xf = x_p.copy()
                        ce_f = np.zeros(n_lk, dtype=float)
                        for j_d in range(n_lk):
                            ce_u[j_d] = xu[3]
                            ce_f[j_d] = xf[3]
                            if j_d < n_lk - 1:
                                xu = Phi_d @ xu + Gamma_d * 1.0
                                xf = Phi_d @ xf
                        r_raw_d = max(0.0, float(np.dot(ce_u, float(c_obj) - ce_f)) / (float(np.dot(ce_u, ce_u)) + 1e-12))
                        r_clin_d = max(0.0, redondear_paso(r_raw_d * fac_dis, paso_dis))
                        r_abs_d = r_clin_d / fac_dis if fac_dis > 1e-12 else r_raw_d
                        x_c = x_p.copy()
                        t_anti_raw = 30.0
                        for j_d in range(1, max(1, n_lim - pasos_p) + 1):
                            x_c = Phi_d @ x_c + Gamma_d * r_abs_d
                            if float(x_c[3]) <= c_meta_d:
                                t_anti_raw = (pasos_p + j_d) * dt_d
                                break
                    t_opt_desc = max(t_step_min, min(30.0, float(np.ceil(t_anti_raw / 0.5 - 1e-9) * 0.5)))
                if es_gas:
                    _, rmse_desc = _evaluar_costo_estabilidad_gas(
                        pk_ctrl=pk_ctrl, c_obj=c_obj, t_cand=t_opt_desc, t_step_min=t_step_min,
                        sobretiro_pct=sobretiro_pct, max_tasa_abs=max_tasa_abs,
                        max_pasos=max_pasos, x_ini=x_ini
                    )
                else:
                    _, rmse_desc = _evaluar_costo_estabilidad_iv(
                        pk_ctrl=pk_ctrl, c_obj=c_obj, t_cand=t_opt_desc, t_step_min=t_step_min,
                        sobretiro_pct=sobretiro_pct, max_tasa_abs=max_tasa_abs,
                        fac_dis=fac_dis, paso_dis=paso_dis, max_pasos=max_pasos, x_ini=x_ini
                    )
                return float(t_opt_desc), float(rmse_desc)
            except Exception:
                return float(t_opt_desc), None
    t_hi = min(30.0, max(t_step_min + 3.0, min(15.0, t_step_min + 4.5)))
    t_cands = np.arange(t_step_min, t_hi + 1e-6, 0.5)
    best_j = None
    best_t = t_step_min
    best_rmse = None
    for tc in t_cands:
        try:
            if es_gas:
                j_val, rmse_val = _evaluar_costo_estabilidad_gas(
                    pk_ctrl=pk_ctrl, c_obj=c_obj, t_cand=float(tc), t_step_min=t_step_min,
                    sobretiro_pct=sobretiro_pct, max_tasa_abs=max_tasa_abs,
                    max_pasos=max_pasos, x_ini=x_ini
                )
            else:
                j_val, rmse_val = _evaluar_costo_estabilidad_iv(
                    pk_ctrl=pk_ctrl, c_obj=c_obj, t_cand=float(tc), t_step_min=t_step_min,
                    sobretiro_pct=sobretiro_pct, max_tasa_abs=max_tasa_abs,
                    fac_dis=fac_dis, paso_dis=paso_dis, max_pasos=max_pasos, x_ini=x_ini
                )
            if best_j is None or j_val < best_j - 1e-9:
                best_j = j_val
                best_t = float(tc)
                best_rmse = float(rmse_val)
        except Exception:
            continue
    return float(best_t), best_rmse




# =============================================================================
# WRAPPERS API HEADLESS MONOFÁRMACO TCI (v3.0.0)
# =============================================================================

def obtener_catalogo_tci_1f() -> Dict[str, Any]:
    """Devuelve defaults, unidades y límites de carga para Monofármaco TCI en los 7 fármacos."""
    return {
        'defaults': {k: dict(v) for k, v in _TCI_MONO_DEFAULTS.items()},
        'unidades_bomba': {k: list(v) for k, v in _TCI_MONO_UNIDADES_BOMBA.items()},
        'unidad_default': dict(_TCI_MONO_UNIDAD_DEF),
        'limites_carga': dict(_TCI_MONO_LIMITES_CARGA),
    }


def _resolver_ce_objetivo_1f(
    farmaco: str,
    modo_objetivo: str,
    objetivo_valor: float,
    modelo_pd: Optional[str],
    edad: float,
) -> Tuple[float, Optional[float]]:
    if modo_objetivo == 'efecto' and modelo_pd and modelo_pd != 'Ninguno':
        ce_inv, msg = _invertir_pd_1f_biseccion(modelo_pd, farmaco, float(objetivo_valor), float(edad))
        if ce_inv is None:
            raise ValueError(f"No se pudo invertir el modelo PD '{modelo_pd}' para objetivo={objetivo_valor}: {msg}")
        return float(ce_inv), float(objetivo_valor)
    return float(objetivo_valor), None


def _disenar_1f_tramos(
    pk, es_gas: bool, ce_obj: float, t_llegada: float, t_fin: float,
    sobretiro_pct: float, max_tasa_abs: float, fac_dis: float, paso_dis: float,
    max_pasos: int = 12,
    ke0_sec: Optional[float] = None, ce_sec_max: Optional[float] = None,
):
    if es_gas:
        return pk.disenar_tramos_causales(
            ce_obj=ce_obj, t_llegada_min=t_llegada, max_pasos=max_pasos,
            sobretiro_pct=sobretiro_pct, val_max=max_tasa_abs, t_max_global=t_fin, dt=0.1,
        )
    return _disenar_infusiones_causales(
        pk, ce_obj=ce_obj, t_llegada_min=t_llegada, max_pasos=max_pasos,
        sobretiro_cp_pct=sobretiro_pct, max_tasa_abs_min=max_tasa_abs,
        factor_tasa_clinica=fac_dis, paso_tasa_clinica=paso_dis,
        t_max_global=t_fin, dt=0.1,
        ke0_sec=ke0_sec, ce_sec_max=ce_sec_max,
    )


def _disenar_1f_fase2(
    pk, es_gas: bool, x_ini: np.ndarray, t_inicio: float, ce_obj2: float,
    t_llegada: float, t_fin: float, sobretiro_pct: float, max_tasa_abs: float,
    fac_dis: float, paso_dis: float, max_pasos: int = 12,
    ke0_sec: Optional[float] = None, ce_sec_max: Optional[float] = None,
):
    if es_gas:
        return pk.disenar_tramos_fase2_causales(
            x_ini=x_ini, t_inicio=t_inicio, ce_obj2=ce_obj2,
            t_llegada_min=t_llegada, max_pasos=max_pasos,
            sobretiro_pct=sobretiro_pct, val_max=max_tasa_abs, t_max_global=t_fin, dt=0.1,
        )
    return _disenar_infusiones_fase2_causales(
        pk, x_ini=x_ini, t_inicio=t_inicio, ce_obj2=ce_obj2,
        t_llegada_min=t_llegada, max_pasos=max_pasos,
        sobretiro_cp_pct=sobretiro_pct, max_tasa_abs_min=max_tasa_abs,
        factor_tasa_clinica=fac_dis, paso_tasa_clinica=paso_dis,
        t_max_global=t_fin, dt=0.1,
        ke0_sec=ke0_sec, ce_sec_max=ce_sec_max,
    )


def _resumir_tiempos_slider(
    t_min_raw: float,
    motivo: str,
    supero: bool,
    t_opt_raw: Optional[float],
    err_opt: Optional[float],
    max_base: float = 15.0,
) -> Dict[str, Any]:
    """Replica exacta de `_aplicar_tmin_a_slider` del Jupyter Notebook canónico."""
    t_step = max(1.0, min(30.0, float(np.ceil(float(t_min_raw) / 0.5 - 1e-9) * 0.5)))
    t_opt_eff = t_step if (t_opt_raw is None or supero) else max(t_step, min(30.0, float(t_opt_raw)))
    max_slider = min(30.0, max(float(max_base), t_step + 5.0, t_opt_eff + 2.0))
    return {
        't_min_min': round(float(t_min_raw), 2),
        't_min_step': round(float(t_step), 1),
        'motivo_t_min': str(motivo),
        'supero_techo': bool(supero),
        't_opt_min': round(float(t_opt_eff), 1),
        'error_t_opt_pct': round(float(err_opt), 2) if err_opt is not None else None,
        'max_slider_min': round(float(max_slider), 1),
    }


def _preparar_contexto_tci_1f(
    farmaco: str,
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    modelo_pk: str,
    ke0_tpeak: str,
    modo_objetivo: str,
    diana_conc: str,
    objetivo_valor: float,
    modelo_pd: Optional[str],
    dilucion_ug_ml: Optional[float],
    unidad: Optional[str],
    sobretiro_cp_pct: float,
    max_tasa: Optional[float],
    flujo_max_ml_h: float,
    fr_rpm: float,
    vt_ml: float,
    fgf_ind: float,
    fgf_mant: float,
    ke0_sec_tpeak: Optional[str],
    ce_sec_max: Optional[float],
) -> Dict[str, Any]:
    """Construye pk_sim, pk_ctrl (plasma/Ce canónico), límites y MEPD idénticos a Jupyter."""
    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))
    es_gas = es_inhalatorio(farmaco)
    defs = _TCI_MONO_DEFAULTS.get(farmaco, {})
    dil = float(dilucion_ug_ml if dilucion_ug_ml is not None else defs.get('dil', 10000.0))
    uni = str(unidad if unidad else _TCI_MONO_UNIDAD_DEF.get(farmaco, 'ml/h'))
    modo_plasma = (
        (not es_gas and str(diana_conc).lower() == 'cp')
        or (es_gas and str(diana_conc).lower().startswith('et'))
    )
    if modo_objetivo == 'efecto' and modelo_pd and modelo_pd != 'Ninguno':
        rpd_info = _rango_pd_monofarmaco(modelo_pd, farmaco, pac.edad)
        modo_plasma = bool(rpd_info.get('usa_cp', False))

    pk_sim = construir_pk_farmaco(
        farmaco, modelo_pk, ke0_tpeak, pac,
        fr_rpm=fr_rpm, vt_ml=vt_ml, fgf_ind=fgf_ind, fgf_mant=fgf_mant,
    )
    es_pbpk = bool(getattr(pk_sim, 'es_pbpk', False)) if es_gas else False

    if es_gas:
        if (not es_pbpk) and float(getattr(pk_sim, 'ke0', 0.0)) <= 1e-6:
            modo_plasma = True
        pk_ctrl = pk_sim
        pk_ctrl.objetivo_en_et = bool(modo_plasma)
        c_inh = INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)
        lim_dial = float(max_tasa) if (max_tasa is not None and es_pbpk) else float(c_inh['dial_max_pct'])
        max_abs = min(float(c_inh['dial_max_pct']), lim_dial) if es_pbpk else float(c_inh['dial_max_pct'])
        motivo_tasa = 'Dial máx'
        fac_dis, paso_dis = 1.0, (0.5 if es_pbpk else 0.1)
        sobretiro_eff = 0.0 if (modo_plasma or not es_pbpk) else float(sobretiro_cp_pct)
    else:
        ke0_real_f = float(getattr(pk_sim, 'ke0', 0.0))
        if ke0_real_f <= 1e-6:
            modo_plasma = True
        if modo_plasma:
            pk_ctrl = ModeloPK(
                nombre=pk_sim.nombre,
                v1=float(pk_sim.v1),
                k10=float(pk_sim.k10), k12=float(pk_sim.k12), k21=float(pk_sim.k21),
                k13=float(pk_sim.k13), k31=float(pk_sim.k31),
                ke0=50.0,
            )
        else:
            pk_ctrl = pk_sim
        lim_def = float(max_tasa if max_tasa is not None else (_TCI_MONO_LIMITES_CARGA[farmaco][1] if farmaco in _TCI_MONO_LIMITES_CARGA else 40.0))
        max_abs, motivo_tasa, _, _ = _max_tasa_abs_y_motivo_multi(
            farmaco, pk_ctrl, {'max_tasa': lim_def, 'flujo_max': float(flujo_max_ml_h), 'dil': dil}, pac.peso
        )
        fac_dis, paso_dis = _diseno_fac_paso_iv(farmaco, uni, pac.peso, dil)
        sobretiro_eff = 0.0 if modo_plasma else float(sobretiro_cp_pct)

    ce_obj, eff_obj = _resolver_ce_objetivo_1f(farmaco, modo_objetivo, float(objetivo_valor), modelo_pd, pac.edad)

    ke0_sec_val = None
    if (not es_gas) and (not modo_plasma) and ke0_sec_tpeak and ce_sec_max is not None and float(ce_sec_max) > 0:
        if str(ke0_sec_tpeak) == 'Ke0 propio del modelo PK':
            _, _, _, _, _, _k2v, _, _, _ = get_pk_params(farmaco, modelo_pk, 'Ninguno', pac.peso, pac.talla, pac.sexo, pac.edad)
            if (_k2v is None or float(_k2v) <= 1e-6) and farmaco == 'Remifentanilo':
                _k2v = max(0.05, 0.595 - 0.007 * (pac.edad - 40.0))
            ke0_sec_val = float(_k2v) if (_k2v is not None and float(_k2v) > 1e-6) else None
        else:
            _, _, _, _, _, _k2v, _, _, _ = get_pk_params(farmaco, modelo_pk, str(ke0_sec_tpeak), pac.peso, pac.talla, pac.sexo, pac.edad)
            ke0_sec_val = float(_k2v) if (_k2v is not None and float(_k2v) > 1e-6) else None
    ce_sec_lim = float(ce_sec_max) if (ke0_sec_val is not None and ce_sec_max is not None) else None

    return {
        'pac': pac,
        'es_gas': es_gas,
        'es_pbpk': es_pbpk,
        'dil': dil,
        'uni': uni,
        'modo_plasma': modo_plasma,
        'pk_sim': pk_sim,
        'pk_ctrl': pk_ctrl,
        'max_abs': max_abs,
        'motivo_tasa': motivo_tasa,
        'fac_dis': fac_dis,
        'paso_dis': paso_dis,
        'sobretiro_eff': sobretiro_eff,
        'ce_obj': ce_obj,
        'eff_obj': eff_obj,
        'ke0_sec_val': ke0_sec_val,
        'ce_sec_lim': ce_sec_lim,
    }


def calcular_tiempos_tci_1f_api(
    farmaco: str,
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    modelo_pk: str,
    ke0_tpeak: str,
    modo_objetivo: str = 'concentracion',
    diana_conc: str = 'Ce',
    objetivo_valor: float = 3.0,
    modelo_pd: Optional[str] = None,
    t_objetivo_min: Optional[float] = None,
    dilucion_ug_ml: Optional[float] = None,
    unidad: Optional[str] = None,
    sobretiro_cp_pct: float = 50.0,
    max_tasa: Optional[float] = None,
    flujo_max_ml_h: float = 1200.0,
    fr_rpm: float = 12.0,
    vt_ml: float = 500.0,
    fgf_ind: float = 8.0,
    fgf_mant: float = 2.0,
    usar_mant: bool = False,
    objetivo_mant: Optional[float] = None,
    t_inicio_mant: float = 15.0,
    ke0_sec_tpeak: Optional[str] = None,
    ce_sec_max: Optional[float] = None,
    max_pasos: int = 12,
) -> Dict[str, Any]:
    """Calcula en vivo t_mín y t_ópt (Fase 1 y opcionalmente Fase 2) sin simular 24 h."""
    n_pasos = max(1, min(12, int(max_pasos)))
    ctx = _preparar_contexto_tci_1f(
        farmaco=farmaco, peso=peso, altura=altura, sexo=sexo, edad=edad,
        modelo_pk=modelo_pk, ke0_tpeak=ke0_tpeak, modo_objetivo=modo_objetivo,
        diana_conc=diana_conc, objetivo_valor=objetivo_valor, modelo_pd=modelo_pd,
        dilucion_ug_ml=dilucion_ug_ml, unidad=unidad, sobretiro_cp_pct=sobretiro_cp_pct,
        max_tasa=max_tasa, flujo_max_ml_h=flujo_max_ml_h, fr_rpm=fr_rpm, vt_ml=vt_ml,
        fgf_ind=fgf_ind, fgf_mant=fgf_mant, ke0_sec_tpeak=ke0_sec_tpeak, ce_sec_max=ce_sec_max,
    )
    pk_ctrl = ctx['pk_ctrl']
    es_gas = ctx['es_gas']
    es_pbpk = ctx['es_pbpk']
    modo_plasma = ctx['modo_plasma']
    sobretiro_eff = ctx['sobretiro_eff']
    max_abs = ctx['max_abs']
    motivo_tasa = ctx['motivo_tasa']
    fac_dis = ctx['fac_dis']
    paso_dis = ctx['paso_dis']
    ce_obj = ctx['ce_obj']
    ke0_sec_val = ctx['ke0_sec_val']
    ce_sec_lim = ctx['ce_sec_lim']

    t_min_1, mot_1, sup_1 = _calcular_t_min_alcanzable_1f(
        pk_ctrl=pk_ctrl, es_gas=es_gas, es_pbpk=es_pbpk,
        modo_plasma=modo_plasma, c_obj=ce_obj, sobretiro_pct=sobretiro_eff,
        max_tasa_abs=max_abs, motivo_tasa=motivo_tasa,
        ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
    )
    t_opt_1, err_1 = (
        _calcular_t_opt_estable_1f(
            pk_ctrl=pk_ctrl, es_gas=es_gas, modo_plasma=modo_plasma, c_obj=ce_obj,
            sobretiro_pct=sobretiro_eff, max_tasa_abs=max_abs,
            fac_dis=fac_dis, paso_dis=paso_dis, t_min_raw=t_min_1, max_pasos=n_pasos,
        ) if not sup_1 else (t_min_1, None)
    )
    f1_res = _resumir_tiempos_slider(t_min_1, mot_1, sup_1, t_opt_1, err_1, max_base=15.0)

    f2_res = None
    if usar_mant and objetivo_mant is not None:
        ce_mant, _ = _resolver_ce_objetivo_1f(farmaco, modo_objetivo, float(objetivo_mant), modelo_pd, ctx['pac'].edad)
        t_m0 = max(2.0, float(t_inicio_mant))
        t_f1_eff = max(float(f1_res['t_min_step']), float(t_objetivo_min) if t_objetivo_min is not None else float(f1_res['t_opt_min']))
        t_corto = max(t_m0 + 2.0, t_f1_eff + 5.0)
        inf_abs_corto, _ = _disenar_1f_tramos(
            pk_ctrl, es_gas, ce_obj, t_f1_eff, t_corto, sobretiro_eff, max_abs, fac_dis, paso_dis,
            max_pasos=n_pasos, ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
        )
        inf_pre_abs = _cortar_escalones_en_tiempo(inf_abs_corto, t_m0)
        x_m0 = _simular_estado_final_tci_1f(pk_ctrl, inf_pre_abs, t_m0)
        t_min_2, mot_2, sup_2 = _calcular_t_min_alcanzable_1f(
            pk_ctrl=pk_ctrl, es_gas=es_gas, es_pbpk=es_pbpk,
            modo_plasma=modo_plasma, c_obj=ce_mant, sobretiro_pct=sobretiro_eff,
            max_tasa_abs=max_abs, motivo_tasa=motivo_tasa, x_ini=x_m0,
            ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
        )
        t_opt_2, err_2 = (
            _calcular_t_opt_estable_1f(
                pk_ctrl=pk_ctrl, es_gas=es_gas, modo_plasma=modo_plasma, c_obj=ce_mant,
                sobretiro_pct=sobretiro_eff, max_tasa_abs=max_abs,
                fac_dis=fac_dis, paso_dis=paso_dis, t_min_raw=t_min_2, max_pasos=n_pasos, x_ini=x_m0,
            ) if not sup_2 else (t_min_2, None)
        )
        f2_res = _resumir_tiempos_slider(t_min_2, mot_2, sup_2, t_opt_2, err_2, max_base=15.0)

    return {
        'farmaco': farmaco,
        'modo_objetivo': modo_objetivo,
        'diana_conc': diana_conc,
        'ce_objetivo': round(float(ce_obj), 4),
        'fase1': f1_res,
        'fase2': f2_res,
    }


def simular_tci_1f_api(
    farmaco: str,
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    modelo_pk: str,
    ke0_tpeak: str,
    modo_objetivo: str = 'concentracion',
    diana_conc: str = 'Ce',
    objetivo_valor: float = 3.0,
    modelo_pd: Optional[str] = None,
    t_objetivo_min: Optional[float] = None,
    dilucion_ug_ml: Optional[float] = None,
    unidad: Optional[str] = None,
    sobretiro_cp_pct: float = 50.0,
    max_tasa: Optional[float] = None,
    flujo_max_ml_h: float = 1200.0,
    fr_rpm: float = 12.0,
    vt_ml: float = 500.0,
    fgf_ind: float = 8.0,
    fgf_mant: float = 2.0,
    usar_mant: bool = False,
    objetivo_mant: Optional[float] = None,
    t_inicio_mant: float = 15.0,
    t_transicion_mant: float = 5.0,
    usar_educcion: bool = False,
    t_educcion_min: float = 60.0,
    dial_educ: float = 0.0,
    fgf_educ: float = 12.0,
    horizonte_min: float = 1440.0,
    t_consulta_min: Optional[float] = None,
    ke0_sec_tpeak: Optional[str] = None,
    ce_sec_max: Optional[float] = None,
    max_pasos: int = 12,
) -> Dict[str, Any]:
    """Ejecuta Monofármaco TCI (7 fármacos, Conc o Efecto PD, 3 fases) sobre plan maestro de 1440 min (24 h)."""
    n_pasos = max(1, min(12, int(max_pasos)))
    ctx = _preparar_contexto_tci_1f(
        farmaco=farmaco, peso=peso, altura=altura, sexo=sexo, edad=edad,
        modelo_pk=modelo_pk, ke0_tpeak=ke0_tpeak, modo_objetivo=modo_objetivo,
        diana_conc=diana_conc, objetivo_valor=objetivo_valor, modelo_pd=modelo_pd,
        dilucion_ug_ml=dilucion_ug_ml, unidad=unidad, sobretiro_cp_pct=sobretiro_cp_pct,
        max_tasa=max_tasa, flujo_max_ml_h=flujo_max_ml_h, fr_rpm=fr_rpm, vt_ml=vt_ml,
        fgf_ind=fgf_ind, fgf_mant=fgf_mant, ke0_sec_tpeak=ke0_sec_tpeak, ce_sec_max=ce_sec_max,
    )
    pac = ctx['pac']
    es_gas = ctx['es_gas']
    es_pbpk = ctx['es_pbpk']
    dil = ctx['dil']
    uni = ctx['uni']
    modo_plasma = ctx['modo_plasma']
    pk_sim = ctx['pk_sim']
    pk_ctrl = ctx['pk_ctrl']
    max_abs = ctx['max_abs']
    motivo_tasa = ctx['motivo_tasa']
    fac_dis = ctx['fac_dis']
    paso_dis = ctx['paso_dis']
    sobretiro_eff = ctx['sobretiro_eff']
    ce_obj = ctx['ce_obj']
    eff_obj = ctx['eff_obj']
    ke0_sec_val = ctx['ke0_sec_val']
    ce_sec_lim = ctx['ce_sec_lim']

    t_min_val, motivo_tmin, sup_1 = _calcular_t_min_alcanzable_1f(
        pk_ctrl, es_gas=es_gas, es_pbpk=es_pbpk,
        modo_plasma=modo_plasma, c_obj=ce_obj, sobretiro_pct=sobretiro_eff,
        max_tasa_abs=max_abs, motivo_tasa=motivo_tasa,
        ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
    )
    t_opt_val, err_opt = (
        _calcular_t_opt_estable_1f(
            pk_ctrl, es_gas=es_gas, modo_plasma=modo_plasma, c_obj=ce_obj,
            sobretiro_pct=sobretiro_eff, max_tasa_abs=max_abs,
            fac_dis=fac_dis, paso_dis=paso_dis, t_min_raw=t_min_val, max_pasos=n_pasos,
        ) if not sup_1 else (t_min_val, None)
    )
    t_obj_eff = max(float(t_min_val), float(t_objetivo_min) if t_objetivo_min is not None else float(t_opt_val))

    t_h = float(horizonte_min)
    t_sim = max(1440.0, t_h, float(t_educcion_min) + 30.0 if usar_educcion else 1440.0)

    inf_abs, inf_clin = _disenar_1f_tramos(
        pk_ctrl, es_gas, ce_obj, t_obj_eff, t_sim, sobretiro_eff, max_abs, fac_dis, paso_dis,
        max_pasos=n_pasos, ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
    )

    ce_mant_res = None
    f2_tiempos = None
    if usar_mant and objetivo_mant is not None and float(t_inicio_mant) < t_sim:
        ce_mant_res, _ = _resolver_ce_objetivo_1f(farmaco, modo_objetivo, float(objetivo_mant), modelo_pd, pac.edad)
        t_m0 = float(t_inicio_mant)
        inf_pre_abs = _cortar_escalones_en_tiempo(inf_abs, t_m0)
        inf_pre_clin = _cortar_escalones_en_tiempo(inf_clin, t_m0)
        x_m0 = _simular_estado_final_tci_1f(pk_ctrl, inf_pre_abs, t_m0)
        t_min_2, mot_2, sup_2 = _calcular_t_min_alcanzable_1f(
            pk_ctrl, es_gas=es_gas, es_pbpk=es_pbpk,
            modo_plasma=modo_plasma, c_obj=ce_mant_res, sobretiro_pct=sobretiro_eff,
            max_tasa_abs=max_abs, motivo_tasa=motivo_tasa, x_ini=x_m0,
            ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
        )
        t_opt_2, err_2 = (
            _calcular_t_opt_estable_1f(
                pk_ctrl, es_gas=es_gas, modo_plasma=modo_plasma, c_obj=ce_mant_res,
                sobretiro_pct=sobretiro_eff, max_tasa_abs=max_abs,
                fac_dis=fac_dis, paso_dis=paso_dis, t_min_raw=t_min_2, max_pasos=n_pasos, x_ini=x_m0,
            ) if not sup_2 else (t_min_2, None)
        )
        f2_tiempos = _resumir_tiempos_slider(t_min_2, mot_2, sup_2, t_opt_2, err_2, max_base=15.0)
        t_trans_eff = max(float(t_min_2), float(t_transicion_mant))
        f2_abs, f2_clin, _ = _disenar_1f_fase2(
            pk_ctrl, es_gas, x_m0, t_m0, ce_mant_res, t_trans_eff, t_sim,
            sobretiro_eff, max_abs, fac_dis, paso_dis,
            max_pasos=n_pasos, ke0_sec=ke0_sec_val, ce_sec_max=ce_sec_lim,
        )
        inf_abs = inf_pre_abs + f2_abs
        inf_clin = inf_pre_clin + f2_clin

    if usar_educcion and float(t_educcion_min) < t_sim:
        t_ed = float(t_educcion_min)
        inf_abs = _cortar_escalones_en_tiempo(inf_abs, t_ed)
        inf_clin = _cortar_escalones_en_tiempo(inf_clin, t_ed)
        if es_gas:
            inf_abs.append((t_ed, t_sim, float(dial_educ)))
            inf_clin.append((t_ed, t_sim, float(dial_educ)))
        else:
            inf_abs.append((t_ed, t_sim, 0.0))
            inf_clin.append((t_ed, t_sim, 0.0))

    t_arr = np.linspace(0.0, t_h, max(60, int(round(t_h * 10)) + 1))
    cp_arr, ce_arr, _ = pk_sim.simular_con_estados(t_arr, inf_abs)
    eff_arr = evaluar_modelo_pd(modelo_pd, farmaco, ce_arr, cp_arr, pac.edad) if (modelo_pd and modelo_pd != 'Ninguno') else None
    ce_sec_arr = (_simular_ce_sec_desde_cp(cp_arr, ke0_sec_val, float(t_arr[1] - t_arr[0]) if len(t_arr) > 1 else 0.1, 0.0) if ke0_sec_val is not None else None)

    inf_clin_h = filtrar_infusiones_hasta(inf_clin, t_h)
    dos = None if es_gas else calcular_dosis_acum_clin(t_arr, inf_clin_h, farmaco, uni, pac.peso, dil)

    consulta_out = None
    if t_consulta_min is not None:
        tc = float(np.clip(t_consulta_min, 0.0, t_h))
        consulta_out = {
            't_min': round(tc, 3),
            'cp': round(float(np.interp(tc, t_arr, cp_arr)), 4),
            'ce': round(float(np.interp(tc, t_arr, ce_arr)), 4),
            'efecto': round(float(np.interp(tc, t_arr, eff_arr)), 3) if eff_arr is not None else None,
            'dosis_acum_mg': round(float(np.interp(tc, t_arr, dos['dosis_acum_mg'])), 4) if dos else None,
            'dosis_acum_ml': round(float(np.interp(tc, t_arr, dos['dosis_acum_ml'])), 4) if dos else None,
        }

    return {
        'farmaco': farmaco,
        'es_inhalatorio': es_gas,
        'modo_objetivo': modo_objetivo,
        'diana_conc': diana_conc,
        'modelo_pk': modelo_pk,
        'ke0_tpeak': ke0_tpeak,
        'modelo_pd': modelo_pd,
        'ce_objetivo': round(float(ce_obj), 4),
        'cp_max_efectivo': round(float(ce_obj) * (1.0 + max(0.0, float(sobretiro_eff)) / 100.0), 4),
        'ce_sec': clean_arr(ce_sec_arr) if ce_sec_arr is not None else None,
        'mepd': ({'ke0_sec': round(float(ke0_sec_val), 4), 'ce_sec_max': round(float(ce_sec_lim), 4), 'max_ce_sec': round(float(np.max(ce_sec_arr)), 4)} if ce_sec_arr is not None else None),
        'efecto_objetivo': round(float(eff_obj), 3) if eff_obj is not None else None,
        'ce_mantenimiento': round(float(ce_mant_res), 4) if ce_mant_res is not None else None,
        't_min_min': round(float(t_min_val), 2),
        'motivo_t_min': motivo_tmin,
        't_opt_min': round(float(t_opt_val), 2),
        'error_t_opt_pct': round(float(err_opt), 2) if err_opt is not None else None,
        't_objetivo_usado_min': round(float(t_obj_eff), 2),
        'fase2_tiempos': f2_tiempos,
        'tiempo': clean_arr(t_arr),
        'cp': clean_arr(cp_arr),
        'ce': clean_arr(ce_arr),
        'efecto': clean_arr(eff_arr) if eff_arr is not None else None,
        'infusiones': _serializar_infusiones_clin(inf_clin_h, farmaco, uni, pac.peso, dil, pk_sim),
        'dosis_acum_mg': clean_arr(dos['dosis_acum_mg']) if dos else None,
        'dosis_acum_ml': clean_arr(dos['dosis_acum_ml']) if dos else None,
        'dosis_total_mg': dos['dosis_total_mg'] if dos else None,
        'dosis_total_ml': dos['dosis_total_ml'] if dos else None,
        'consulta': consulta_out,
    }


def replanificar_tci_1f_dinamico_api(
    farmaco: str,
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    modelo_pk: str,
    ke0_tpeak: str,
    t_actual_min: float,
    infusiones_previas: List[Tuple[float, float, float]],
    nuevo_objetivo_valor: float,
    modo_objetivo: str = 'concentracion',
    diana_conc: str = 'Ce',
    modelo_pd: Optional[str] = None,
    t_transicion_min: Optional[float] = None,
    retraso_aplicacion_s: float = 10.0,
    dilucion_ug_ml: Optional[float] = None,
    unidad: Optional[str] = None,
    sobretiro_cp_pct: float = 50.0,
    max_tasa: Optional[float] = None,
    flujo_max_ml_h: float = 1200.0,
    fr_rpm: float = 12.0,
    vt_ml: float = 500.0,
    fgf_ind: float = 8.0,
    fgf_mant: float = 2.0,
    horizonte_min: float = 1440.0,
    max_pasos: int = 12,
) -> Dict[str, Any]:
    """Replanifica Monofármaco TCI en vivo a t_cambio = t_actual + retraso_aplicacion_s (default +10 s)."""
    n_pasos = max(1, min(12, int(max_pasos)))
    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))
    es_gas = es_inhalatorio(farmaco)
    defs = _TCI_MONO_DEFAULTS.get(farmaco, {})
    dil = float(dilucion_ug_ml if dilucion_ug_ml is not None else defs.get('dil', 10000.0))
    uni = str(unidad if unidad else _TCI_MONO_UNIDAD_DEF.get(farmaco, 'ml/h'))
    modo_plasma = (not es_gas and str(diana_conc).lower() == 'cp') or (es_gas and str(diana_conc).lower().startswith('et'))

    pk = construir_pk_farmaco(
        farmaco, modelo_pk, ke0_tpeak, pac,
        fr_rpm=fr_rpm, vt_ml=vt_ml, fgf_ind=fgf_ind, fgf_mant=fgf_mant,
    )
    t_cambio = float(t_actual_min) + float(retraso_aplicacion_s) / 60.0
    t_h = max(float(horizonte_min), t_cambio + 30.0)
    t_sim = max(1440.0, t_h)

    fac_u = 1.0 if es_gas else float(_factor_unidad_iv(farmaco, uni, pac.peso, dil)[0])
    inf_prev_clin = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas]
    inf_pre_clin = _cortar_escalones_en_tiempo(inf_prev_clin, t_cambio)
    inf_pre_abs = [(a, b, v / max(fac_u, 1e-12)) for a, b, v in inf_pre_clin]
    x_cambio = _simular_estado_final_tci_1f(pk, inf_pre_abs, t_cambio)

    ce_nuevo, eff_nuevo = _resolver_ce_objetivo_1f(farmaco, modo_objetivo, float(nuevo_objetivo_valor), modelo_pd, pac.edad)

    if es_gas:
        max_abs, motivo_tasa = float(INHAL_PBPK_CONSTANTES.get(farmaco, SEVO_PBPK_CONSTANTES)['dial_max_pct']), 'Tope vaporizador'
        fac_dis, paso_dis = 1.0, 0.5
    else:
        lim_def = float(max_tasa if max_tasa is not None else (_TCI_MONO_LIMITES_CARGA[farmaco][1] if farmaco in _TCI_MONO_LIMITES_CARGA else 40.0))
        max_abs, motivo_tasa, _, _ = _max_tasa_abs_y_motivo_multi(farmaco, pk, {'max_tasa': lim_def, 'flujo_max': float(flujo_max_ml_h), 'dil': dil}, pac.peso)
        fac_dis, paso_dis = _diseno_fac_paso_iv(farmaco, uni, pac.peso, dil)

    t_min_val, motivo_tmin, _ = _calcular_t_min_alcanzable_1f(
        pk, es_gas=es_gas, es_pbpk=(bool(pk.es_pbpk) if es_gas else False),
        modo_plasma=modo_plasma, c_obj=ce_nuevo, sobretiro_pct=float(sobretiro_cp_pct),
        max_tasa_abs=max_abs, motivo_tasa=motivo_tasa, x_ini=x_cambio,
    )
    t_opt_val, _ = _calcular_t_opt_estable_1f(
        pk, es_gas=es_gas, modo_plasma=modo_plasma, c_obj=ce_nuevo,
        sobretiro_pct=float(sobretiro_cp_pct), max_tasa_abs=max_abs,
        fac_dis=fac_dis, paso_dis=paso_dis, t_min_raw=t_min_val, max_pasos=n_pasos, x_ini=x_cambio,
    )
    t_trans = max(float(t_min_val), float(t_transicion_min) if t_transicion_min is not None else float(t_opt_val))

    f2_abs, f2_clin, _ = _disenar_1f_fase2(
        pk, es_gas, x_cambio, t_cambio, ce_nuevo, t_trans, t_sim,
        float(sobretiro_cp_pct), max_abs, fac_dis, paso_dis, max_pasos=n_pasos,
    )
    inf_total_abs = inf_pre_abs + f2_abs
    inf_total_clin = filtrar_infusiones_hasta(inf_pre_clin + f2_clin, t_h)

    t_arr = np.linspace(0.0, t_h, max(60, int(round(t_h * 10)) + 1))
    cp_arr, ce_arr, _ = pk.simular_con_estados(t_arr, inf_total_abs)
    eff_arr = evaluar_modelo_pd(modelo_pd, farmaco, ce_arr, cp_arr, pac.edad) if (modelo_pd and modelo_pd != 'Ninguno') else None
    dos = None if es_gas else calcular_dosis_acum_clin(t_arr, inf_total_clin, farmaco, uni, pac.peso, dil)

    return {
        'farmaco': farmaco,
        't_actual_min': round(float(t_actual_min), 3),
        't_cambio_min': round(float(t_cambio), 3),
        'ce_objetivo_nuevo': round(float(ce_nuevo), 4),
        'efecto_objetivo_nuevo': round(float(eff_nuevo), 3) if eff_nuevo is not None else None,
        't_min_min': round(float(t_min_val), 2),
        'motivo_t_min': motivo_tmin,
        't_opt_min': round(float(t_opt_val), 2),
        't_transicion_usado_min': round(float(t_trans), 2),
        'tiempo': clean_arr(t_arr),
        'cp': clean_arr(cp_arr),
        'ce': clean_arr(ce_arr),
        'efecto': clean_arr(eff_arr) if eff_arr is not None else None,
        'infusiones': _serializar_infusiones_clin(inf_total_clin, farmaco, uni, pac.peso, dil, pk),
        'dosis_acum_mg': clean_arr(dos['dosis_acum_mg']) if dos else None,
        'dosis_acum_ml': clean_arr(dos['dosis_acum_ml']) if dos else None,
        'dosis_total_mg': dos['dosis_total_mg'] if dos else None,
        'dosis_total_ml': dos['dosis_total_ml'] if dos else None,
    }


def simular_tci_1f_stop_api(
    farmaco: str,
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    modelo_pk: str,
    ke0_tpeak: str,
    t_stop_min: float,
    infusiones_previas: List[Tuple[float, float, float]],
    modelo_pd: Optional[str] = None,
    dilucion_ug_ml: Optional[float] = None,
    unidad: Optional[str] = None,
    dial_educ: float = 0.0,
    fgf_educ: float = 12.0,
    fr_rpm: float = 12.0,
    vt_ml: float = 500.0,
    ventana_washout_min: float = 60.0,
) -> Dict[str, Any]:
    """Proyecta el lavado post-STOP para Monofármaco TCI en t_stop con dosis acumulada (mg / mL)."""
    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))
    es_gas = es_inhalatorio(farmaco)
    defs = _TCI_MONO_DEFAULTS.get(farmaco, {})
    dil = float(dilucion_ug_ml if dilucion_ug_ml is not None else defs.get('dil', 10000.0))
    uni = str(unidad if unidad else _TCI_MONO_UNIDAD_DEF.get(farmaco, 'ml/h'))

    pk = construir_pk_farmaco(
        farmaco, modelo_pk, ke0_tpeak, pac,
        fr_rpm=fr_rpm, vt_ml=vt_ml, fgf_ind=8.0, fgf_mant=float(fgf_educ),
    )
    t_s = max(0.5, float(t_stop_min))
    t_fin = t_s + float(ventana_washout_min)
    fac_u = 1.0 if es_gas else float(_factor_unidad_iv(farmaco, uni, pac.peso, dil)[0])

    inf_prev_clin = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas]
    inf_stop_clin = _cortar_escalones_en_tiempo(inf_prev_clin, t_s)
    inf_stop_clin.append((t_s, t_fin, float(dial_educ) if es_gas else 0.0))
    inf_stop_abs = [(a, b, v / max(fac_u, 1e-12)) for a, b, v in inf_stop_clin]

    t_arr = np.linspace(0.0, t_fin, max(60, int(round(t_fin * 10)) + 1))
    cp_arr, ce_arr, _ = pk.simular_con_estados(t_arr, inf_stop_abs)
    eff_arr = evaluar_modelo_pd(modelo_pd, farmaco, ce_arr, cp_arr, pac.edad) if (modelo_pd and modelo_pd != 'Ninguno') else None
    dos = None if es_gas else calcular_dosis_acum_clin(t_arr, inf_stop_clin, farmaco, uni, pac.peso, dil)

    mask_w = t_arr >= t_s - 1e-6
    return {
        'farmaco': farmaco,
        't_stop_min': round(t_s, 3),
        'estado_en_stop': {
            'cp': round(float(np.interp(t_s, t_arr, cp_arr)), 4),
            'ce': round(float(np.interp(t_s, t_arr, ce_arr)), 4),
            'efecto': round(float(np.interp(t_s, t_arr, eff_arr)), 3) if eff_arr is not None else None,
            'dosis_acum_mg': round(float(np.interp(t_s, t_arr, dos['dosis_acum_mg'])), 4) if dos else None,
            'dosis_acum_ml': round(float(np.interp(t_s, t_arr, dos['dosis_acum_ml'])), 4) if dos else None,
        },
        'tiempo_washout_rel': clean_arr(t_arr[mask_w] - t_s),
        'cp_washout': clean_arr(cp_arr[mask_w]),
        'ce_washout': clean_arr(ce_arr[mask_w]),
        'efecto_washout': clean_arr(eff_arr[mask_w]) if eff_arr is not None else None,
    }
