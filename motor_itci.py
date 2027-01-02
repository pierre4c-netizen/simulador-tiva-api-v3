"""TIVA Flow Backend v3.0.0 — Motor Multi-Fármaco iTCI (9 pares 2F + 3 tripletes 3F),
Educción/STOP titulado, Replanificación Dinámica (+10 s) y Dosis Acumulada (mg / mL).
Fuente única de verdad: llaves 100 % canónicas del notebook de Jupyter (sin alias legacy).
"""
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

from catalogos import (
    CATALOGO_FARMACOS,
    INHAL_PBPK_CONSTANTES,
    SEVO_PBPK_CONSTANTES,
    es_inhalatorio,
    calcular_mac_inhalatorio_mapleson,
    calcular_mac_sevo_mapleson,
)
from farmaco_math import FarmacoMatematica, get_pk_params, clean_arr
from sevo_pbpk import (
    resolver_ke0_sevo,
    calcular_fisiologia_lerou_2001,
    _construir_matriz_pbpk_sevo,
    _avanzar_pbpk_paso_exacto,
    simular_sevoflurano_1f,
    simular_sevoflurano_pbpk_1f,
)
from motor_multi import MULTI_FARMACOS_META, MULTI_INTERACCIONES, evaluar_interaccion_multi

# =============================================================================
# 1. UTILIDADES MATEMÁTICAS (EXPONENCIAL DE MATRIZ 5x5 EN NUMPY PURO)
# =============================================================================
def expm_5x5(M: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(M, ord=np.inf))
    s = max(0, int(np.ceil(np.log2(max(norm, 1e-12)))) + 1)
    A = M / (2.0 ** s)
    res = np.eye(5, dtype=float)
    term = np.eye(5, dtype=float)
    for k in range(1, 15):
        term = (term @ A) / k
        res += term
    for _ in range(s):
        res = res @ res
    return res


def redondear_paso(valor: float, paso: float) -> float:
    if paso <= 0:
        return valor
    return round(round(valor / paso) * paso, 6)


# =============================================================================
# 2. MODELOS PK DE 3 COMPARTIMENTOS + SITIO EFECTOR (SCHNIDER & MINTO)
# =============================================================================
@dataclass
class Paciente:
    edad: float = 40.0
    peso: float = 70.0
    talla: float = 170.0
    sexo: str = 'M'

    @property
    def lbm(self) -> float:
        if self.sexo.upper() == 'M':
            return 1.1 * self.peso - 128.0 * (self.peso / self.talla) ** 2
        return 1.07 * self.peso - 148.0 * (self.peso / self.talla) ** 2


@dataclass
class ModeloPK:
    nombre: str
    v1: float
    k10: float
    k12: float
    k21: float
    k13: float
    k31: float
    ke0: float

    def discretizar(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        A = np.array([
            [-(self.k10 + self.k12 + self.k13), self.k21, self.k31, 0.0],
            [self.k12, -self.k21, 0.0, 0.0],
            [self.k13, 0.0, -self.k31, 0.0],
            [self.ke0 / self.v1, 0.0, 0.0, -self.ke0]
        ], dtype=float)
        M = np.zeros((5, 5), dtype=float)
        M[:4, :4] = A * dt
        M[0, 4] = dt
        E = expm_5x5(M)
        return E[:4, :4], E[:4, 4]

    def simular(self, t_grid: np.ndarray,
                perfusiones: List[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
        """Simula Cp(t) y Ce(t) exactos para infusiones escalonadas."""
        dt = float(t_grid[1] - t_grid[0])
        Phi, Gamma = self.discretizar(dt)
        n = len(t_grid)
        u_arr = np.zeros(n, dtype=float)

        t_left = t_grid
        t_right = t_grid + dt
        for t0, t1, rate in perfusiones:
            if rate <= 0.0 or t1 <= t0:
                continue
            ov = np.maximum(0.0, np.minimum(t_right, t1) - np.maximum(t_left, t0))
            u_arr += rate * (ov / dt)

        x = np.zeros(4, dtype=float)
        cp = np.zeros(n, dtype=float)
        ce = np.zeros(n, dtype=float)
        for i in range(n):
            cp[i] = x[0] / self.v1
            ce[i] = x[3]
            if i < n - 1:
                x = Phi @ x + Gamma * u_arr[i]
        return cp, ce

    def simular_con_estados(self, t_grid: np.ndarray,
                            perfusiones: List[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Igual que simular(), pero devuelve tambien la matriz de estados (n, 4) para lavado instantaneo."""
        dt = float(t_grid[1] - t_grid[0])
        Phi, Gamma = self.discretizar(dt)
        n = len(t_grid)
        u_arr = np.zeros(n, dtype=float)
        t_left = t_grid
        t_right = t_grid + dt
        for t0, t1, rate in perfusiones:
            if rate <= 0.0 or t1 <= t0:
                continue
            ov = np.maximum(0.0, np.minimum(t_right, t1) - np.maximum(t_left, t0))
            u_arr += rate * (ov / dt)

        x = np.zeros(4, dtype=float)
        estados = np.zeros((n, 4), dtype=float)
        cp = np.zeros(n, dtype=float)
        ce = np.zeros(n, dtype=float)
        for i in range(n):
            estados[i] = x
            cp[i] = x[0] / self.v1
            ce[i] = x[3]
            if i < n - 1:
                x = Phi @ x + Gamma * u_arr[i]
        return cp, ce, estados

    def simular_lavado(self, x_ini: np.ndarray, duracion_min: float = 30.0,
                       dt: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simula el lavado sin infusion (u = 0) desde un estado exacto x_ini."""
        Phi, _ = self.discretizar(dt)
        t_rel = np.arange(0.0, duracion_min + dt * 0.5, dt)
        n = len(t_rel)
        x = x_ini.copy()
        cp = np.zeros(n, dtype=float)
        ce = np.zeros(n, dtype=float)
        for i in range(n):
            cp[i] = x[0] / self.v1
            ce[i] = x[3]
            if i < n - 1:
                x = Phi @ x
        return t_rel, cp, ce

    def calcular_pausa_tci_anticipada(
        self,
        x_ini: np.ndarray,
        ce_obj_bajo: float,
        factor_clin: float,
        paso_clin: float,
        max_pausa_min: float = 30.0,
        dt: float = 0.1,
        t_llegada_deseado: Optional[float] = None
    ) -> Tuple[int, np.ndarray]:
        """
        Algoritmo TCI de anticipacion de pausa (evita sobrecaida / undershoot de Ce por inercia ke0):
        Encuentra el instante exacto de reinicio de la bomba (antes de que Ce toque ce_obj_bajo)
        tal que el valle minimo (nadir) de Ce aterrice justo en ce_obj_bajo sin hundirse.
        Devuelve (idx_pausa_opt, x_en_idx_pausa).
        """
        if float(x_ini[3]) <= ce_obj_bajo + 1e-6:
            return 0, x_ini.copy()

        Phi, Gamma = self.discretizar(dt)
        n_max = max(1, int(round(max_pausa_min / dt)))

        # Precalcular trayectoria de pausa pura (u = 0) hasta que Ce cruce ce_obj_bajo
        estados_pausa = [x_ini.copy()]
        x = x_ini.copy()
        for _ in range(n_max):
            x = Phi @ x
            estados_pausa.append(x.copy())
            if float(x[3]) <= ce_obj_bajo:
                break
        k_max = len(estados_pausa) - 1
        if k_max <= 1:
            return k_max, estados_pausa[k_max].copy()

        # Horizonte de evaluacion tras reiniciar bomba (15 min para estimar tasa de sosten y nadir)
        n_look = int(round(15.0 / dt))
        # Precalcular respuesta unitaria en n_look pasos (reutilizable para cualquier k)
        xu = np.zeros(4, dtype=float)
        ce_u = np.zeros(n_look, dtype=float)
        for j in range(n_look):
            ce_u[j] = xu[3]
            if j < n_look - 1:
                xu = Phi @ xu + Gamma * 1.0
        den_u = float(np.dot(ce_u, ce_u)) + 1e-12

        def nadir_ce_para_pausa(k: int) -> float:
            xf = estados_pausa[k].copy()
            ce_f = np.zeros(n_look, dtype=float)
            for j in range(n_look):
                ce_f[j] = xf[3]
                if j < n_look - 1:
                    xf = Phi @ xf
            r_raw = max(0.0, float(np.dot(ce_u, ce_obj_bajo - ce_f)) / den_u)
            r_clin = max(0.0, redondear_paso(r_raw * factor_clin, paso_clin))
            r_abs = r_clin / factor_clin
            ce_tot = ce_f + r_abs * ce_u
            # Evaluar el valle minimo en los primeros 6 min tras reiniciar
            n_valle = min(n_look, int(round(6.0 / dt)))
            return float(np.min(ce_tot[:n_valle]))

        # Busqueda binaria del mayor k cuyo nadir de Ce no caiga por debajo de ce_obj_bajo
        lo, hi = 0, k_max
        best_k = 0
        best_err = abs(nadir_ce_para_pausa(0) - ce_obj_bajo)
        while lo <= hi:
            mid = (lo + hi) // 2
            nadir = nadir_ce_para_pausa(mid)
            err = abs(nadir - ce_obj_bajo)
            if err < best_err:
                best_err = err
                best_k = mid
            if nadir >= ce_obj_bajo:
                lo = mid + 1
            else:
                hi = mid - 1

        if t_llegada_deseado is not None:
            ce_ini_0 = float(x_ini[3])
            c_meta = ce_obj_bajo + 0.05 * (ce_ini_0 - ce_obj_bajo)

            def _t_llegada_para_k(k_c: int) -> float:
                if float(estados_pausa[k_c][3]) <= c_meta:
                    return k_c * dt
                xf = estados_pausa[k_c].copy()
                ce_f = np.zeros(n_look, dtype=float)
                for j in range(n_look):
                    ce_f[j] = xf[3]
                    if j < n_look - 1:
                        xf = Phi @ xf
                r_raw = max(0.0, float(np.dot(ce_u, ce_obj_bajo - ce_f)) / den_u)
                r_clin = max(0.0, redondear_paso(r_raw * factor_clin, paso_clin))
                r_abs = r_clin / factor_clin if factor_clin > 1e-12 else r_raw
                ce_tot = ce_f + r_abs * ce_u
                for j in range(n_look):
                    if float(ce_tot[j]) <= c_meta:
                        return (k_c + j) * dt
                return (k_c + n_look) * dt

            t_anti = _t_llegada_para_k(best_k)
            if float(t_llegada_deseado) < t_anti - 0.15:
                lo2, hi2 = best_k, k_max
                k_sel = k_max
                while lo2 <= hi2:
                    mid2 = (lo2 + hi2) // 2
                    if _t_llegada_para_k(mid2) <= float(t_llegada_deseado) + 0.05:
                        k_sel = mid2
                        hi2 = mid2 - 1
                    else:
                        lo2 = mid2 + 1
                best_k = k_sel

        return best_k, estados_pausa[best_k].copy()

    def simular_descenso_a_objetivo(
        self,
        x_ini: np.ndarray,
        ce_obj_bajo: float,
        factor_clin: float,
        paso_clin: float,
        duracion_min: float = 40.0,
        dt: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """
        Simula pausa TCI anticipada (sin sobrecaida de Ce) hasta bajar a ce_obj_bajo y luego
        tasa constante redondeada para sostener ce_obj_bajo (ej. Remifentanilo 2.5 ng/mL en extubacion despierto).
        Devuelve (t_rel, cp, ce, t_pausa_min, tasa_clin_mant).
        """
        Phi, Gamma = self.discretizar(dt)
        t_rel = np.arange(0.0, duracion_min + dt * 0.5, dt)
        n = len(t_rel)

        # 1) Fase de pausa TCI anticipada (u = 0) para aterrizar suave en ce_obj_bajo sin undershoot
        idx_pausa, x_tras_pausa = self.calcular_pausa_tci_anticipada(
            x_ini=x_ini, ce_obj_bajo=ce_obj_bajo,
            factor_clin=factor_clin, paso_clin=paso_clin,
            max_pausa_min=duracion_min, dt=dt
        )
        idx_pausa = min(idx_pausa, n - 1)
        t_pausa = float(t_rel[idx_pausa])

        # 2) Ajustar tasa constante desde idx_pausa hasta el final para sostener ce_obj_bajo
        n_rest = n - idx_pausa
        tasa_clin = 0.0
        tasa_abs = 0.0
        if n_rest > 2 and ce_obj_bajo > 0.0:
            xf = x_tras_pausa.copy()
            xu = np.zeros(4, dtype=float)
            ce_f = np.zeros(n_rest, dtype=float)
            ce_u = np.zeros(n_rest, dtype=float)
            for j in range(n_rest):
                ce_f[j] = xf[3]
                ce_u[j] = xu[3]
                if j < n_rest - 1:
                    xf = Phi @ xf
                    xu = Phi @ xu + Gamma * 1.0
            num = float(np.dot(ce_u, ce_obj_bajo - ce_f))
            den = float(np.dot(ce_u, ce_u)) + 1e-12
            r_abs_raw = max(0.0, num / den)
            tasa_clin = max(0.0, redondear_paso(r_abs_raw * factor_clin, paso_clin))
            tasa_abs = tasa_clin / factor_clin

        # 3) Simular trayectoria completa (pausa + mantenimiento bajo)
        x = x_ini.copy()
        cp = np.zeros(n, dtype=float)
        ce = np.zeros(n, dtype=float)
        for i in range(n):
            cp[i] = x[0] / self.v1
            ce[i] = x[3]
            if i < n - 1:
                u = tasa_abs if i >= idx_pausa else 0.0
                x = Phi @ x + Gamma * u
        return t_rel, cp, ce, t_pausa, tasa_clin


def crear_pk_propofol_schnider(p: Paciente) -> ModeloPK:
    v1 = 4.27
    v2 = max(1.0, 18.9 - 0.391 * (p.edad - 53.0))
    v3 = 238.0
    cl1 = max(0.1, 1.89 + 0.0456 * (p.peso - 77.0) - 0.0681 * (p.lbm - 59.0) + 0.0264 * (p.talla - 177.0))
    cl2 = max(0.1, 1.29 - 0.024 * (p.edad - 53.0))
    cl3 = 0.836
    return ModeloPK('Propofol (Schnider)', v1, cl1 / v1, cl2 / v1, cl2 / v2, cl3 / v1, cl3 / v3, 0.456)


def crear_pk_remifentanilo_minto(p: Paciente) -> ModeloPK:
    v1 = max(0.5, 5.1 - 0.0201 * (p.edad - 40.0) + 0.072 * (p.lbm - 55.0))
    v2 = max(0.5, 9.82 - 0.0811 * (p.edad - 40.0) + 0.108 * (p.lbm - 55.0))
    v3 = 5.42
    cl1 = max(0.1, 2.6 - 0.0162 * (p.edad - 40.0) + 0.0191 * (p.lbm - 55.0))
    cl2 = max(0.1, 2.05 - 0.0301 * (p.edad - 40.0))
    cl3 = max(0.01, 0.076 - 0.00113 * (p.edad - 40.0))
    ke0 = max(0.05, 0.595 - 0.007 * (p.edad - 40.0))
    return ModeloPK('Remifentanilo (Minto)', v1, cl1 / v1, cl2 / v1, cl2 / v2, cl3 / v1, cl3 / v3, ke0)


# =============================================================================
# 3. SUPERFICIES DE INTERACCIÓN IV + IV (BLOQUE 1: 5 PAREJAS)
# =============================================================================
META_IV_OBJ: Dict[str, Dict[str, object]] = {
    'Propofol': {
        'conc_u': 'ug/mL', 'dil_def': 10000.0, 'u_def': 'ml/h',
        'tasa_def': 40.0, 'tasa_mant_cap': 12.0, 'ke0_fb': 0.456,
        'ce_max_iso': 6.5, 'ce_min_grid': 0.2, 'ce_xlim_iso': 8.5,
        'color_cp': '#1976d2', 'color_ce': '#0d47a1', 'color_shade': '#90caf9',
    },
    'Remifentanilo': {
        'conc_u': 'ng/mL', 'dil_def': 20.0, 'u_def': 'ml/h',
        'tasa_def': 0.80, 'tasa_mant_cap': 0.45, 'ke0_fb': 0.595,
        'ce_max_iso': 10.0, 'ce_min_grid': 0.5, 'ce_xlim_iso': 14.0,
        'color_cp': '#f4511e', 'color_ce': '#bf360c', 'color_shade': '#ffab91',
    },
    'Fentanilo': {
        'conc_u': 'ng/mL', 'dil_def': 10.0, 'u_def': 'ml/h',
        'tasa_def': 30.0, 'tasa_mant_cap': 8.0, 'ke0_fb': 0.147,
        'ce_max_iso': 6.0, 'ce_min_grid': 0.3, 'ce_xlim_iso': 6.5,
        'color_cp': '#ab47bc', 'color_ce': '#6a1b9a', 'color_shade': '#ce93d8',
    },
    'Ketamina': {
        'conc_u': 'ng/mL', 'dil_def': 1000.0, 'u_def': 'ml/h',
        'tasa_def': 15.0, 'tasa_mant_cap': 1.5, 'ke0_fb': 0.238,
        'ce_max_iso': 800.0, 'ce_min_grid': 40.0, 'ce_xlim_iso': 900.0,
        'color_cp': '#26a69a', 'color_ce': '#00695c', 'color_shade': '#80cbc4',
    },
    'Sevoflurano': {
        'conc_u': '%', 'dil_def': 1.0, 'u_def': 'Dial (%) + FGF',
        'tasa_def': 4.0, 'tasa_mant_cap': 4.0, 'ke0_fb': 0.198,
        'ce_max_iso': 4.5, 'ce_min_grid': 0.1, 'ce_xlim_iso': 5.0,
        'color_cp': '#ff9800', 'color_ce': '#e65100', 'color_shade': '#ffcc80',
        'es_gas': True,
    },
}




T_MAX_SIM_MIN = 1440.0  # Plan maestro causal precalculado hasta 24 horas (1440 min)


def _modelo_usa_etsev(nombre_modelo: str) -> bool:
    """En iTCI (PBPK Lerou-Mapleson con control de vaporizador según FGF, FR y VT),
    todos los modelos inhalatorios apuntan directamente a Ce (sitio efector cerebral)."""
    return False


class ModeloGasPK:
    """Modelo inhalatorio polimorfico con ModeloPK (PBPK Lerou-Mapleson 2001 o Control etSEV% + Ke0)."""

    def __init__(
        self,
        farmaco: str,
        paciente: Paciente,
        es_pbpk: bool = True,
        ke0: float = 0.0,
        fgf_lmin: float = 1.0,
        fr_rpm: float = 12.0,
        tv_ml: float = 500.0,
        nombre: str = '',
        fgf_ind_lmin: Optional[float] = None,
        fgf_auto: bool = True,
        fgf_min_lmin: float = 0.5,
        fgf_max_mant_lmin: float = 4.0
    ):
        self.farmaco = farmaco
        self.paciente = paciente
        self.es_gas = True
        self.es_pbpk = bool(es_pbpk)
        self.objetivo_en_et = False
        self.ke0 = float(ke0) if not self.es_pbpk else 0.198
        self.fgf_lmin = max(0.3, float(fgf_lmin))
        self.fgf_ind_lmin = max(0.3, float(fgf_ind_lmin)) if fgf_ind_lmin is not None else self.fgf_lmin
        self.fgf_auto = bool(fgf_auto)
        self.fgf_min_lmin = max(0.3, float(fgf_min_lmin))
        self.fgf_max_mant_lmin = max(self.fgf_min_lmin + 0.2, float(fgf_max_mant_lmin))
        self.t_fgf_ind_fin = 0.0
        self.tramos_fgf: List[Tuple[float, float, float]] = []
        self.fr_rpm = max(4.0, float(fr_rpm))
        self.tv_ml = max(50.0, float(tv_ml))
        self.nombre = nombre or (
            f"{farmaco} (Lerou-Mapleson PBPK)" if self.es_pbpk else f"{farmaco} (Control etSEV%)"
        )
        sex_str = 'Femenino' if paciente.sexo == 'F' else 'Masculino'
        self.fisiol = calcular_fisiologia_lerou_2001(
            paciente.peso, paciente.talla, sex_str, paciente.edad, farmaco=farmaco
        ) if self.es_pbpk else None
        self._pbpk_cache: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray]] = {}

    def fgf_en_tiempo(self, t_min: float) -> float:
        if not self.es_pbpk:
            return float(self.fgf_lmin)
        tr_f = getattr(self, 'tramos_fgf', None)
        if tr_f:
            for a, b, f_val in tr_f:
                if a - 1e-6 <= t_min < b - 1e-6:
                    return round(float(f_val), 1)
            return round(float(tr_f[-1][2]), 1)
        t_fi = float(getattr(self, 't_fgf_ind_fin', 0.0))
        if t_fi > 1e-6 and t_min < t_fi - 1e-6:
            return round(float(getattr(self, 'fgf_ind_lmin', self.fgf_lmin)), 1)
        return round(float(self.fgf_lmin), 1)

    def _pbpk_operadores(
        self,
        dial_pct: float,
        dt: float,
        fgf_lmin: Optional[float] = None,
        fr_rpm: Optional[float] = None,
        tv_ml: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        fgf_eff = max(0.2, float(self.fgf_lmin if fgf_lmin is None else fgf_lmin))
        fr_eff = max(4.0, float(self.fr_rpm if fr_rpm is None else fr_rpm))
        tv_eff = max(50.0, float(self.tv_ml if tv_ml is None else tv_ml))
        key = (round(float(dial_pct), 3), round(fgf_eff, 3), round(fr_eff, 2), round(tv_eff, 1), round(float(dt), 4))
        if key not in self._pbpk_cache:
            from scipy.linalg import expm
            A_mat, b_vec = _construir_matriz_pbpk_sevo(
                self.fisiol, float(dial_pct), fgf_eff, fr_eff, tv_eff, farmaco=self.farmaco
            )
            M_aug = np.zeros((17, 17), dtype=float)
            M_aug[:16, :16] = A_mat * dt
            M_aug[:16, 16] = b_vec * dt
            E = expm(M_aug)
            self._pbpk_cache[key] = (E[:16, :16], E[:16, 16])
        return self._pbpk_cache[key]

    def _propagar_bloque(
        self,
        y0: np.ndarray,
        val_pct: float,
        n_steps: int,
        dt: float,
        fgf_lmin: Optional[float] = None,
        fr_rpm: Optional[float] = None,
        tv_ml: Optional[float] = None
    ):
        if self.es_pbpk:
            E_A, E_b = self._pbpk_operadores(val_pct, dt, fgf_lmin=fgf_lmin, fr_rpm=fr_rpm, tv_ml=tv_ml)
            et = np.empty(n_steps, dtype=float)
            ce = np.empty(n_steps, dtype=float)
            curr = y0.copy()
            for k in range(n_steps):
                curr = E_A @ curr + E_b
                et[k] = max(0.0, float(curr[3]))
                ce[k] = max(0.0, float(curr[7]))
            return et, ce, curr
        else:
            et = np.full(n_steps, max(0.0, float(val_pct)), dtype=float)
            ce = np.empty(n_steps, dtype=float)
            curr = float(y0[0])
            if self.ke0 <= 1e-6:
                ce[:] = et
                curr = float(val_pct)
            else:
                decay = float(np.exp(-self.ke0 * dt))
                gain = 1.0 - decay
                for k in range(n_steps):
                    curr = curr * decay + float(val_pct) * gain
                    ce[k] = max(0.0, curr)
            return et, ce, np.array([curr, max(0.0, float(val_pct))], dtype=float)

    def simular_con_estados(
        self,
        t_grid: np.ndarray,
        tramos: List[Tuple[float, float, float]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(t_grid)
        dt = float(t_grid[1] - t_grid[0]) if n > 1 else 0.1
        u_step = np.zeros(max(0, n - 1), dtype=float)
        if n > 1:
            t_mid = t_grid[:-1] + 0.5 * dt
            for a, b, val in tramos:
                mask = (t_mid >= a) & (t_mid < b)
                u_step[mask] = float(val)

        if self.es_pbpk:
            sol = np.zeros((n, 16), dtype=float)
            curr = np.zeros(16, dtype=float)
            i = 0
            tr_f = getattr(self, 'tramos_fgf', None)
            if tr_f and n > 1:
                fgf_step = np.full(n - 1, float(self.fgf_lmin), dtype=float)
                t_mid_f = t_grid[:-1] + 0.5 * dt
                for a_f, b_f, v_f in tr_f:
                    fgf_step[(t_mid_f >= a_f) & (t_mid_f < b_f)] = float(v_f)
            else:
                t_fi = float(getattr(self, 't_fgf_ind_fin', 0.0))
                fgf_ind = float(getattr(self, 'fgf_ind_lmin', self.fgf_lmin))
                fgf_step = np.where(t_grid[:-1] < t_fi - 1e-6, fgf_ind, self.fgf_lmin) if t_fi > 1e-6 else np.full(n - 1, self.fgf_lmin, dtype=float)
            n_seg = n - 1
            while i < n_seg:
                v_i = u_step[i]
                f_i = fgf_step[i]
                j = i + 1
                while j < n_seg and abs(u_step[j] - v_i) < 1e-9 and abs(fgf_step[j] - f_i) < 1e-9:
                    j += 1
                E_A, E_b = self._pbpk_operadores(v_i, dt, fgf_lmin=f_i)
                for k in range(i, j):
                    curr = E_A @ curr + E_b
                    sol[k + 1] = curr
                i = j
            sol = np.clip(sol, 0.0, None)
            return sol[:, 3].copy(), sol[:, 7].copy(), sol
        else:
            sol = np.zeros((n, 2), dtype=float)
            et_arr = np.zeros(n, dtype=float)
            ce_arr = np.zeros(n, dtype=float)
            curr = 0.0
            decay = float(np.exp(-self.ke0 * dt)) if self.ke0 > 1e-6 else 0.0
            gain = 1.0 - decay
            for k in range(n - 1):
                v = float(u_step[k])
                et_arr[k + 1] = v
                if self.ke0 <= 1e-6:
                    curr = v
                else:
                    curr = curr * decay + v * gain
                ce_arr[k + 1] = max(0.0, curr)
                sol[k + 1, 0] = ce_arr[k + 1]
                sol[k + 1, 1] = v
            return et_arr, ce_arr, sol

    def simular_lavado(
        self,
        x_ini: np.ndarray,
        duracion_min: float = 40.0,
        dt: float = 0.1,
        dial_lavado: float = 0.0,
        fgf_lavado: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_rel = np.arange(0.0, duracion_min + dt * 0.5, dt)
        n = len(t_rel)
        d_lav = max(0.0, float(dial_lavado))
        if self.es_pbpk:
            in_g = np.empty(n, dtype=float)
            et = np.empty(n, dtype=float)
            ce = np.empty(n, dtype=float)
            curr = np.asarray(x_ini, dtype=float).copy()
            in_g[0] = max(0.0, float(curr[0]))
            et[0] = max(0.0, float(curr[3]))
            ce[0] = max(0.0, float(curr[7]))
            fgf_use = float(fgf_lavado) if fgf_lavado is not None else self.fgf_lmin
            E_A, E_b = self._pbpk_operadores(d_lav, dt, fgf_lmin=fgf_use)
            for k in range(1, n):
                curr = E_A @ curr + E_b
                in_g[k] = max(0.0, float(curr[0]))
                et[k] = max(0.0, float(curr[3]))
                ce[k] = max(0.0, float(curr[7]))
            self._last_lavado_in = in_g
            return t_rel, et, ce
        else:
            self._last_lavado_in = None
            et = np.full(n, d_lav, dtype=float)
            ce = np.zeros(n, dtype=float)
            curr = float(x_ini[0])
            ce[0] = max(0.0, curr)
            et[0] = float(x_ini[1]) if len(x_ini) > 1 else ce[0]
            if self.ke0 > 1e-6:
                decay = float(np.exp(-self.ke0 * dt))
                gain = 1.0 - decay
                for k in range(1, n):
                    curr = curr * decay + d_lav * gain
                    ce[k] = max(0.0, curr)
            else:
                ce[1:] = d_lav
            return t_rel, et, ce

    def _ce_actual(self, y: np.ndarray) -> float:
        if getattr(self, 'objetivo_en_et', False):
            return max(0.0, float(y[3])) if self.es_pbpk else max(0.0, float(y[1] if len(y) > 1 else y[0]))
        return max(0.0, float(y[7])) if self.es_pbpk else max(0.0, float(y[0]))

    def _resolver_bloque_valor(
        self,
        y_ini: np.ndarray,
        ce_obj: float,
        n_steps: int,
        dt: float,
        es_carga: bool,
        val_max: float,
        techo_et: float,
        techo_ce: float,
        paso: float = 0.1,
        fgf_lmin: Optional[float] = None
    ) -> Tuple[float, np.ndarray]:
        en_et = bool(getattr(self, 'objetivo_en_et', False))
        if not self.es_pbpk and (self.ke0 <= 1e-6 or en_et):
            v = redondear_paso(float(np.clip(ce_obj, 0.0, min(val_max, techo_et))), paso)
            _, _, y_fin = self._propagar_bloque(y_ini, v, n_steps, dt)
            return v, y_fin

        i_ini = max(0, int(round(n_steps * 0.65))) if es_carga else 0
        # Biseccion 1D rapida sobre val in [0, val_max] (monotonia estricta en etSEV o CeSEV)
        lo, hi = 0.0, float(val_max)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            et_m, ce_m, _ = self._propagar_bloque(y_ini, mid, n_steps, dt, fgf_lmin=fgf_lmin)
            serie_m = et_m if en_et else ce_m
            if float(np.mean(serie_m[i_ini:])) < ce_obj:
                lo = mid
            else:
                hi = mid
        v = redondear_paso(0.5 * (lo + hi), paso)
        v = float(np.clip(v, 0.0, val_max))

        # Freno estricto de sobretiro alveolar (etSEV) y cerebral (CeSEV con inercia)
        t_iner = float(np.clip(2.0 / max(1e-3, self.ke0), 2.0, 15.0)) if not self.es_pbpk else 6.0
        n_iner = max(1, int(round(t_iner / dt)))
        v_mant_est = float(np.clip(ce_obj * (1.25 if self.es_pbpk else 1.0), 0.0, val_max))

        et_b, ce_b, y_fin = self._propagar_bloque(y_ini, v, n_steps, dt, fgf_lmin=fgf_lmin)
        while v > paso:
            if en_et:
                excede_et = float(np.max(et_b)) > max(techo_ce * 1.04, ce_obj + 0.12)
                excede_ce = False
            else:
                excede_et = float(np.max(et_b)) > techo_et * 1.02
                excede_ce = False
                if es_carga:
                    _, ce_post, _ = self._propagar_bloque(y_fin, v_mant_est, n_iner, dt, fgf_lmin=self.fgf_lmin)
                    if max(float(np.max(ce_b)), float(np.max(ce_post))) > techo_ce:
                        excede_ce = True
            if not (excede_et or excede_ce):
                break
            v = round(v - paso, 4)
            et_b, ce_b, y_fin = self._propagar_bloque(y_ini, v, n_steps, dt, fgf_lmin=fgf_lmin)
        return v, y_fin

    def disenar_tramos_causales(
        self,
        ce_obj: float,
        t_llegada_min: float,
        max_pasos: int,
        sobretiro_pct: float,
        val_max: float,
        t_max_global: float = T_MAX_SIM_MIN,
        dt: float = 0.1
    ) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
        techo_et = ce_obj * (1.0 + max(0.0, sobretiro_pct) / 100.0)
        techo_ce = ce_obj * 1.05
        t_c1 = float(max(2.0, round(t_llegada_min * 2.0) / 2.0))
        cortes_cand = [t_c1, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]
        cortes: List[float] = []
        for c in cortes_cand:
            if c < t_c1 - 1e-6 or c >= t_max_global - 10.0:
                continue
            if not cortes or c >= cortes[-1] + 3.0:
                cortes.append(float(c))
        cortes = cortes[:max(0, max_pasos - 1)]
        puntos = [0.0] + cortes + [t_max_global]
        bloques = [(puntos[i], puntos[i + 1]) for i in range(len(puntos) - 1)]
        self.t_fgf_ind_fin = float(bloques[0][1]) if (self.es_pbpk and abs(self.fgf_ind_lmin - self.fgf_lmin) > 1e-6) else 0.0

        y_curr = np.zeros(16, dtype=float) if self.es_pbpk else np.zeros(2, dtype=float)
        tramos: List[Tuple[float, float, float]] = []
        tramos_fgf: List[Tuple[float, float, float]] = []
        usar_fgf_auto = bool(self.es_pbpk and getattr(self, 'fgf_auto', False) and not getattr(self, 'objetivo_en_et', False))
        fgf_min = max(0.3, float(getattr(self, 'fgf_min_lmin', 0.5)))
        fgf_max_mant = max(fgf_min + 0.2, float(getattr(self, 'fgf_max_mant_lmin', 4.0)))
        fgf_max_ind = max(fgf_min + 0.2, float(self.fgf_ind_lmin))
        v_prev_mant: Optional[float] = None

        for idx_b, (a, b) in enumerate(bloques):
            dur = b - a
            n_steps = max(1, int(round(dur / dt)))
            if usar_fgf_auto:
                dt_bis = 0.5 if dur > 60.0 else dt
                n_bis = max(1, int(round(dur / dt_bis)))
                if idx_b == 0:
                    v0, _ = self._resolver_bloque_valor(
                        y_curr, ce_obj, n_steps, dt, es_carga=True, val_max=val_max,
                        techo_et=techo_et, techo_ce=techo_ce, paso=0.5, fgf_lmin=fgf_max_ind
                    )
                    best_c = None
                    v_est = round(float(np.clip(ce_obj * 1.5, 0.5, val_max)) * 2.0) / 2.0
                    n_iner = max(1, int(round(6.0 / dt)))
                    for v_cand in sorted(set([max(0.5, v0), min(val_max, v0 + 0.5)])):
                        lo_f, hi_f = fgf_min, fgf_max_ind
                        for _ in range(8):
                            mid_f = 0.5 * (lo_f + hi_f)
                            et_m, ce_m, _ = self._propagar_bloque(y_curr, v_cand, n_steps, dt, fgf_lmin=mid_f)
                            if float(ce_m[-1]) < ce_obj and float(np.max(et_m)) <= techo_et * 1.02:
                                lo_f = mid_f
                            else:
                                hi_f = mid_f
                        fgf_c = round(float(np.clip(0.5 * (lo_f + hi_f), fgf_min, fgf_max_ind)), 1)
                        et_b, ce_b, y_f = self._propagar_bloque(y_curr, v_cand, n_steps, dt, fgf_lmin=fgf_c)
                        _, ce_post, _ = self._propagar_bloque(y_f, v_est, n_iner, dt, fgf_lmin=max(fgf_min, 1.0))
                        while fgf_c > fgf_min + 0.05 and (
                            float(np.max(et_b)) > techo_et * 1.02 or max(float(np.max(ce_b)), float(np.max(ce_post))) > techo_ce
                        ):
                            fgf_c = round(fgf_c - 0.1, 1)
                            et_b, ce_b, y_f = self._propagar_bloque(y_curr, v_cand, n_steps, dt, fgf_lmin=fgf_c)
                            _, ce_post, _ = self._propagar_bloque(y_f, v_est, n_iner, dt, fgf_lmin=max(fgf_min, 1.0))
                        err_c = (
                            abs(float(ce_b[-1]) - ce_obj) / max(ce_obj, 1e-6) * 100.0
                            + 3.0 * max(0.0, (float(np.max(ce_b)) - techo_ce) / max(ce_obj, 1e-6) * 100.0)
                            + 0.2 * v_cand
                        )
                        if best_c is None or err_c < best_c[0]:
                            best_c = (err_c, v_cand, fgf_c, y_f)
                    _, v, fgf_b, y_curr = best_c
                    v_prev_mant = v
                else:
                    d_base = max(0.5, float(np.ceil(ce_obj / 0.5 - 1e-9) * 0.5))
                    d_max_m = v_prev_mant if v_prev_mant is not None else min(val_max, d_base + 1.0)
                    cands_d = sorted(set([
                        round(d, 1) for d in (d_base, d_base + 0.5, d_base + 1.0)
                        if d <= d_max_m + 1e-6 and d <= val_max + 1e-6
                    ]))
                    if not cands_d:
                        cands_d = [min(val_max, d_base)]
                    best_m = None
                    for v_cand in cands_d:
                        lo_f, hi_f = fgf_min, fgf_max_mant
                        for _ in range(8):
                            mid_f = 0.5 * (lo_f + hi_f)
                            _, ce_m, _ = self._propagar_bloque(y_curr, v_cand, n_bis, dt_bis, fgf_lmin=mid_f)
                            if float(np.mean(ce_m)) < ce_obj:
                                lo_f = mid_f
                            else:
                                hi_f = mid_f
                        fgf_c = round(float(np.clip(0.5 * (lo_f + hi_f), fgf_min, fgf_max_mant)), 1)
                        _, ce_b, _ = self._propagar_bloque(y_curr, v_cand, n_bis, dt_bis, fgf_lmin=fgf_c)
                        err_rel = (ce_b - ce_obj) / max(ce_obj, 1e-6) * 100.0
                        rmse_b = float(np.sqrt(np.mean(err_rel ** 2)))
                        max_e_b = float(np.max(np.abs(err_rel)))
                        sc = rmse_b + 0.35 * max_e_b + 0.15 * fgf_c
                        if best_m is None or sc < best_m[0]:
                            best_m = (sc, v_cand, fgf_c)
                    _, v, fgf_b = best_m
                    v_prev_mant = v
                    _, _, y_curr = self._propagar_bloque(y_curr, v, n_steps, dt, fgf_lmin=fgf_b)
                if tramos and abs(tramos[-1][2] - v) < 1e-9 and tramos_fgf and abs(tramos_fgf[-1][2] - fgf_b) < 1e-9:
                    tramos[-1] = (tramos[-1][0], b, v)
                    tramos_fgf[-1] = (tramos_fgf[-1][0], b, fgf_b)
                else:
                    tramos.append((a, b, v))
                    tramos_fgf.append((a, b, fgf_b))
            else:
                fgf_b = self.fgf_ind_lmin if (idx_b == 0 and self.es_pbpk) else self.fgf_lmin
                v, y_curr = self._resolver_bloque_valor(
                    y_curr, ce_obj, n_steps, dt,
                    es_carga=(idx_b == 0), val_max=val_max,
                    techo_et=techo_et, techo_ce=techo_ce, paso=(0.5 if self.es_pbpk else 0.1),
                    fgf_lmin=fgf_b
                )
                cambia_fgf = bool(idx_b == 1 and self.es_pbpk and abs(self.fgf_ind_lmin - self.fgf_lmin) > 1e-6)
                if tramos and abs(tramos[-1][2] - v) < 1e-9 and (not cambia_fgf):
                    tramos[-1] = (tramos[-1][0], b, v)
                    if self.es_pbpk and tramos_fgf:
                        tramos_fgf[-1] = (tramos_fgf[-1][0], b, fgf_b)
                else:
                    tramos.append((a, b, v))
                    if self.es_pbpk:
                        tramos_fgf.append((a, b, fgf_b))
        self.tramos_fgf = list(tramos_fgf) if self.es_pbpk else []
        return list(tramos), list(tramos)

    def calcular_pausa_tci_anticipada(
        self,
        y_ini: np.ndarray,
        ce_obj_bajo: float,
        val_max: float = 6.0,
        paso: float = 0.5,
        max_pausa_min: float = 45.0,
        dt: float = 0.1,
        fgf_lav_lmin: Optional[float] = None,
        fr_rpm: Optional[float] = None,
        tv_ml: Optional[float] = None,
        t_llegada_deseado: Optional[float] = None
    ) -> Tuple[int, np.ndarray]:
        """
        Pausa TCI anticipada para gases (analoga a ModeloPK):
        Encuentra la pausa mas larga (dial = 0% con lavado a alto FGF cuando fgf_auto esta activo)
        cuyo valle minimo (nadir) de CeSEV (o etSEV si objetivo_en_et) tras reabrir el vaporizador
        aterrice en ce_obj_bajo sin hundirse por inercia alveolar/cerebral.
        """
        y0 = np.asarray(y_ini, dtype=float).copy()
        if self._ce_actual(y0) <= ce_obj_bajo + 1e-6:
            return 0, y0
        usar_alto_fgf = bool(self.es_pbpk and getattr(self, 'fgf_auto', False))
        fgf_lav = float(fgf_lav_lmin) if fgf_lav_lmin is not None else (
            float(self.fgf_ind_lmin) if usar_alto_fgf else float(self.fgf_lmin)
        )
        n_max = max(1, int(round(max_pausa_min / dt)))
        estados = [y0.copy()]
        y = y0.copy()
        for _ in range(n_max):
            _, _, y = self._propagar_bloque(y, 0.0, 1, dt, fgf_lmin=fgf_lav, fr_rpm=fr_rpm, tv_ml=tv_ml)
            estados.append(y.copy())
            if self._ce_actual(y) <= ce_obj_bajo:
                break
        k_max = len(estados) - 1
        if k_max <= 1:
            return k_max, estados[k_max].copy()

        en_et = bool(getattr(self, 'objetivo_en_et', False))
        if self.es_pbpk and not en_et:
            v_mant_est = float(np.clip(max(paso, np.ceil(ce_obj_bajo / paso - 1e-9) * paso + paso), 0.0, val_max))
            fgf_reopen = float(np.clip(2.0, getattr(self, 'fgf_min_lmin', 0.5), getattr(self, 'fgf_max_mant_lmin', 4.0))) if usar_alto_fgf else float(self.fgf_lmin)
        else:
            v_mant_est = redondear_paso(float(np.clip(ce_obj_bajo, 0.0, val_max)), paso)
            fgf_reopen = float(self.fgf_lmin)
        n_look = int(round((8.0 if self.es_pbpk else 6.0) / dt))

        def _nadir(k: int) -> float:
            et_m, ce_m, _ = self._propagar_bloque(estados[k], v_mant_est, n_look, dt, fgf_lmin=fgf_reopen, fr_rpm=fr_rpm, tv_ml=tv_ml)
            serie = et_m if en_et else ce_m
            return float(np.min(serie))

        lo, hi = 0, k_max
        best_k = 0
        best_err = abs(_nadir(0) - ce_obj_bajo)
        while lo <= hi:
            mid = (lo + hi) // 2
            nad = _nadir(mid)
            err = abs(nad - ce_obj_bajo)
            if err < best_err:
                best_err = err
                best_k = mid
            if nad >= ce_obj_bajo:
                lo = mid + 1
            else:
                hi = mid - 1

        if t_llegada_deseado is not None:
            ce_ini_0 = self._ce_actual(y0)
            c_meta = ce_obj_bajo + 0.05 * (ce_ini_0 - ce_obj_bajo)

            def _t_llegada_gas_k(k_c: int) -> float:
                if self._ce_actual(estados[k_c]) <= c_meta:
                    return k_c * dt
                et_m, ce_m, _ = self._propagar_bloque(estados[k_c], v_mant_est, n_look, dt, fgf_lmin=fgf_reopen, fr_rpm=fr_rpm, tv_ml=tv_ml)
                serie = et_m if en_et else ce_m
                for j in range(len(serie)):
                    if float(serie[j]) <= c_meta:
                        return (k_c + j + 1) * dt
                return (k_c + n_look) * dt

            t_anti = _t_llegada_gas_k(best_k)
            if float(t_llegada_deseado) < t_anti - 0.15:
                lo2, hi2 = best_k, k_max
                k_sel = k_max
                while lo2 <= hi2:
                    mid2 = (lo2 + hi2) // 2
                    if _t_llegada_gas_k(mid2) <= float(t_llegada_deseado) + 0.05:
                        k_sel = mid2
                        hi2 = mid2 - 1
                    else:
                        lo2 = mid2 + 1
                best_k = k_sel

        return best_k, estados[best_k].copy()

    def disenar_tramos_fase2_causales(
        self,
        x_ini: np.ndarray,
        t_inicio: float,
        ce_obj2: float,
        t_llegada_min: float,
        max_pasos: int,
        sobretiro_pct: float,
        val_max: float,
        t_max_global: float = T_MAX_SIM_MIN,
        dt: float = 0.1,
        fr_rpm_f2: Optional[float] = None,
        tv_ml_f2: Optional[float] = None
    ) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], float]:
        y_curr = np.asarray(x_ini, dtype=float).copy()
        tramos: List[Tuple[float, float, float]] = []
        tramos_fgf_f2: List[Tuple[float, float, float]] = []
        fr_f2 = self.fr_rpm if fr_rpm_f2 is None else max(4.0, float(fr_rpm_f2))
        tv_f2 = self.tv_ml if tv_ml_f2 is None else max(50.0, float(tv_ml_f2))
        t_pausa = 0.0
        t_arr = float(t_inicio)

        ce_ini = self._ce_actual(y_curr)
        tol = max(0.05, 0.03 * max(ce_obj2, 0.5))
        es_desc = ce_ini > ce_obj2 + tol
        es_asc = ce_ini < ce_obj2 - tol

        if es_desc:
            paso_g = 0.5 if self.es_pbpk else 0.1
            fgf_lav_f2 = round(float(self.fgf_ind_lmin), 1) if (self.es_pbpk and getattr(self, 'fgf_auto', False)) else round(float(self.fgf_lmin), 1)
            pasos_p_anti, _ = self.calcular_pausa_tci_anticipada(
                y_ini=y_curr, ce_obj_bajo=ce_obj2, val_max=val_max,
                paso=paso_g, max_pausa_min=min(45.0, t_max_global - t_inicio), dt=dt,
                fgf_lav_lmin=fgf_lav_f2, fr_rpm=fr_f2, tv_ml=tv_f2
            )
            pasos_p, y_curr = self.calcular_pausa_tci_anticipada(
                y_ini=y_curr, ce_obj_bajo=ce_obj2, val_max=val_max,
                paso=paso_g, max_pausa_min=min(45.0, t_max_global - t_inicio), dt=dt,
                fgf_lav_lmin=fgf_lav_f2, fr_rpm=fr_f2, tv_ml=tv_f2,
                t_llegada_deseado=t_llegada_min
            )
            desc_acelerado = pasos_p > pasos_p_anti
            t_pausa = round(pasos_p * dt, 1)
            t_arr = min(t_max_global, round(t_inicio + t_pausa, 1))
            if t_arr > t_inicio + 1e-6:
                tramos.append((t_inicio, t_arr, 0.0))
                if self.es_pbpk:
                    tramos_fgf_f2.append((t_inicio, t_arr, fgf_lav_f2))

        if t_arr >= t_max_global - 1.0:
            return list(tramos), list(tramos), t_pausa

        techo_et = ce_obj2 * (1.0 + max(0.0, sobretiro_pct) / 100.0)
        techo_ce = ce_obj2 * 1.05
        if es_asc:
            t_c1 = float(max(2.0, round(t_llegada_min * 1.15)))
            offsets = [t_c1, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]
        elif es_desc and desc_acelerado:
            offsets = [5.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]
        else:
            offsets = [15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]

        cortes: List[float] = []
        for off in offsets:
            c = round(t_arr + off, 1)
            if c >= t_max_global - 10.0:
                continue
            if not cortes or c >= cortes[-1] + 3.0:
                cortes.append(float(c))
        cortes = cortes[:max(0, max_pasos - 1)]
        puntos = [t_arr] + cortes + [t_max_global]
        bloques = [(puntos[i], puntos[i + 1]) for i in range(len(puntos) - 1)]

        usar_fgf_auto = bool(self.es_pbpk and getattr(self, 'fgf_auto', False) and not getattr(self, 'objetivo_en_et', False))
        fgf_min = max(0.3, float(getattr(self, 'fgf_min_lmin', 0.5)))
        fgf_max_mant = max(fgf_min + 0.2, float(getattr(self, 'fgf_max_mant_lmin', 4.0)))
        v_prev_m2: Optional[float] = None
        for idx_b, (a, b) in enumerate(bloques):
            dur = b - a
            n_steps = max(1, int(round(dur / dt)))
            if usar_fgf_auto:
                dt_bis = 0.5 if dur > 60.0 else dt
                n_bis = max(1, int(round(dur / dt_bis)))
                es_subida = bool(es_asc and idx_b == 0)
                fgf_hi = max(fgf_max_mant, float(self.fgf_ind_lmin)) if es_subida else fgf_max_mant
                d_base = max(0.5, float(np.ceil(ce_obj2 / 0.5 - 1e-9) * 0.5))
                if es_subida:
                    cands_d = sorted(set([
                        round(d, 1) for d in (d_base, d_base + 0.5, d_base + 1.0, d_base + 1.5, d_base + 2.0)
                        if d <= val_max + 1e-6
                    ]))
                else:
                    d_max_m = v_prev_m2 if v_prev_m2 is not None else min(val_max, d_base + 1.0)
                    cands_d = sorted(set([
                        round(d, 1) for d in (d_base, d_base + 0.5, d_base + 1.0)
                        if d <= d_max_m + 1e-6 and d <= val_max + 1e-6
                    ]))
                if not cands_d:
                    cands_d = [min(val_max, d_base)]
                best_m = None
                for v_cand in cands_d:
                    lo_f, hi_f = fgf_min, fgf_hi
                    for _ in range(8):
                        mid_f = 0.5 * (lo_f + hi_f)
                        _, ce_m, _ = self._propagar_bloque(y_curr, v_cand, n_bis, dt_bis, fgf_lmin=mid_f, fr_rpm=fr_f2, tv_ml=tv_f2)
                        val_cmp = float(ce_m[-1]) if es_subida else float(np.mean(ce_m))
                        if val_cmp < ce_obj2:
                            lo_f = mid_f
                        else:
                            hi_f = mid_f
                    fgf_c = round(float(np.clip(0.5 * (lo_f + hi_f), fgf_min, fgf_hi)), 1)
                    _, ce_b, _ = self._propagar_bloque(y_curr, v_cand, n_bis, dt_bis, fgf_lmin=fgf_c, fr_rpm=fr_f2, tv_ml=tv_f2)
                    err_rel = (ce_b - ce_obj2) / max(ce_obj2, 1e-6) * 100.0
                    rmse_b = float(np.sqrt(np.mean(err_rel ** 2)))
                    max_e_b = float(np.max(np.abs(err_rel)))
                    pen_ov = 3.0 * max(0.0, (float(np.max(ce_b)) - techo_ce) / max(ce_obj2, 1e-6) * 100.0) if es_subida else 0.0
                    sc = rmse_b + 0.35 * max_e_b + pen_ov + 0.15 * fgf_c
                    if best_m is None or sc < best_m[0]:
                        best_m = (sc, v_cand, fgf_c)
                _, v, fgf_b = best_m
                if not es_subida:
                    v_prev_m2 = v
                _, _, y_curr = self._propagar_bloque(y_curr, v, n_steps, dt, fgf_lmin=fgf_b, fr_rpm=fr_f2, tv_ml=tv_f2)
                if tramos and tramos[-1][2] > 1e-9 and abs(tramos[-1][2] - v) < 1e-9 and tramos_fgf_f2 and abs(tramos_fgf_f2[-1][2] - fgf_b) < 1e-9:
                    tramos[-1] = (tramos[-1][0], b, v)
                    tramos_fgf_f2[-1] = (tramos_fgf_f2[-1][0], b, fgf_b)
                else:
                    tramos.append((a, b, v))
                    tramos_fgf_f2.append((a, b, fgf_b))
            else:
                v, y_curr = self._resolver_bloque_valor(
                    y_curr, ce_obj2, n_steps, dt,
                    es_carga=(es_asc and idx_b == 0), val_max=val_max,
                    techo_et=techo_et, techo_ce=techo_ce, paso=(0.5 if self.es_pbpk else 0.1)
                )
                if tramos and tramos[-1][2] > 1e-9 and abs(tramos[-1][2] - v) < 1e-9:
                    tramos[-1] = (tramos[-1][0], b, v)
                    if self.es_pbpk and tramos_fgf_f2:
                        tramos_fgf_f2[-1] = (tramos_fgf_f2[-1][0], b, round(float(self.fgf_lmin), 1))
                else:
                    tramos.append((a, b, v))
                    if self.es_pbpk:
                        tramos_fgf_f2.append((a, b, round(float(self.fgf_lmin), 1)))
        if self.es_pbpk:
            prev_f = [(a0, min(b0, t_inicio), f0) for (a0, b0, f0) in getattr(self, 'tramos_fgf', []) if a0 < t_inicio - 1e-6]
            self.tramos_fgf = prev_f + tramos_fgf_f2
        return list(tramos), list(tramos), t_pausa


def _tasa_max_interna_iv(farmaco: str, tasa_slider: float, peso: float) -> float:
    """Convierte el tope de carga del slider a unidad interna PK (mg/min Propofol; ug/min Remi/Fenta/Keta)."""
    if farmaco == 'Propofol':
        return (float(tasa_slider) * float(peso)) / 60.0
    if farmaco == 'Remifentanilo':
        return float(tasa_slider) * float(peso)
    if farmaco == 'Fentanilo':
        return (float(tasa_slider) * float(peso)) / 60.0
    if farmaco == 'Ketamina':
        return (float(tasa_slider) * float(peso) * 1000.0) / 60.0
    return (float(tasa_slider) * float(peso)) / 60.0


def _flujo_max_interno_iv(farmaco: str, flujo_ml_h: float, dil_ug_ml: float) -> float:
    """Convierte el flujo maximo de bomba (mL/h) a unidad interna PK (mg/min Propofol; ug/min resto)."""
    flujo = max(10.0, float(flujo_ml_h))
    if farmaco == 'Propofol':
        return (flujo * max(100.0, float(dil_ug_ml))) / 60000.0
    return (flujo * max(1.0, float(dil_ug_ml))) / 60.0


def _factor_unidad_iv(farmaco: str, unidad: str, peso: float, dil_ug_ml: float) -> Tuple[float, float, int]:
    """Devuelve (factor_desde_unidad_interna, paso_redondeo, decimales) para cualquier farmaco IV (unidades oficiales Manual Monofarmaco)."""
    p = max(1.0, float(peso))
    if farmaco == 'Propofol':
        d_eff = max(100.0, float(dil_ug_ml))
        if unidad in ('ml/h', 'mL/h (segun dilucion)'):
            return 60000.0 / d_eff, 0.5, 1
        if unidad == 'gotas/min':
            return 20000.0 / d_eff, 1.0, 0
        if unidad == 'microgotas/min':
            return 60000.0 / d_eff, 1.0, 0
        if unidad == 'mg/min':
            return 1.0, 0.01, 2
        fn, paso, dec = UNIDADES_PROPOFOL.get(unidad, UNIDADES_PROPOFOL['mg/kg/h'])
        return fn(p), paso, dec
    if farmaco == 'Remifentanilo':
        d_eff = max(1.0, float(dil_ug_ml))
        if unidad in ('ml/h', 'mL/h (segun dilucion)'):
            return 60.0 / d_eff, 0.5, 1
        if unidad == 'gotas/min':
            return 20.0 / d_eff, 1.0, 0
        if unidad == 'microgotas/min':
            return 60.0 / d_eff, 1.0, 0
        if unidad == 'ug/min':
            return 1.0, 0.01, 2
        fn, paso, dec = UNIDADES_REMIFENTANILO.get(unidad, UNIDADES_REMIFENTANILO['ug/kg/min'])
        return fn(p), paso, dec
    if farmaco == 'Fentanilo':
        d_eff = max(1.0, float(dil_ug_ml))
        if unidad in ('ml/h', 'mL/h (segun dilucion)'):
            return 60.0 / d_eff, 0.5, 1
        if unidad == 'gotas/min':
            return 20.0 / d_eff, 1.0, 0
        if unidad == 'microgotas/min':
            return 60.0 / d_eff, 1.0, 0
        if unidad == 'ug/kg/h':
            return 60.0 / p, 0.01, 2
        if unidad == 'ug/h':
            return 60.0, 5.0, 0
        if unidad == 'ug/min':
            return 1.0, 0.01, 2
        return 60.0 / p, 0.01, 2
    if farmaco == 'Ketamina':
        d_eff = max(1.0, float(dil_ug_ml))
        if unidad in ('ml/h', 'mL/h (segun dilucion)'):
            return 60.0 / d_eff, 0.5, 1
        if unidad == 'gotas/min':
            return 20.0 / d_eff, 1.0, 0
        if unidad == 'microgotas/min':
            return 60.0 / d_eff, 1.0, 0
        if unidad == 'mg/min':
            return 1.0 / 1000.0, 0.01, 2
        if unidad == 'mg/kg/h':
            return 60.0 / (1000.0 * p), 0.01, 2
        if unidad == 'ug/kg/min':
            return 1.0 / p, 1.0, 0
        if unidad == 'mg/h':
            return 60.0 / 1000.0, 1.0, 0
        return 60.0 / (1000.0 * p), 0.01, 2
    if farmaco == 'Sevoflurano':
        return 1.0, 0.1, 1
    return 60.0 / p, 0.5, 1


def _es_unidad_goteo_iv(unidad: str) -> bool:
    """True solo para goteo gravitacional (gotas/min o microgotas/min), unico caso con cuantizacion nativa propia."""
    return str(unidad) in ('gotas/min', 'microgotas/min')


def _diseno_fac_paso_iv(farmaco: str, unidad: str, peso: float, dil_ug_ml: float) -> Tuple[float, float]:
    """Devuelve (factor, paso) canonico de cuantizacion para diseno TCI/iTCI.
    Todas las unidades de bomba continua cuantizan en ml/h (paso 0.5) para que el numero de cambios,
    tiempos de corte y curva Cp/Ce sean invariantes al cambiar de unidad.
    Solo gotas/min y microgotas/min cuantizan nativamente en gotas enteras."""
    u_dis = unidad if _es_unidad_goteo_iv(unidad) else 'ml/h'
    fac_d, paso_d, _ = _factor_unidad_iv(farmaco, u_dis, peso, dil_ug_ml)
    return float(fac_d), float(paso_d)


def _convertir_perfs_a_unidad(
    perfs_abs: List[Tuple[float, float, float]],
    farmaco: str,
    unidad: str,
    peso: float,
    dil_ug_ml: float,
) -> List[Tuple[float, float, float]]:
    """Convierte tramos internos (t0, t1, r_abs) a la unidad clinica seleccionada sin alterar el numero de cambios."""
    fac_u, _, dec_u = _factor_unidad_iv(farmaco, unidad, peso, dil_ug_ml)
    return [(float(a), float(b), round(float(r) * fac_u, dec_u)) for (a, b, r) in perfs_abs]


def _crear_pk_fallback_iv(farmaco: str, pac: Paciente):
    """Crea un ModeloPK o ModeloGasPK de respaldo."""
    if farmaco == 'Sevoflurano':
        return ModeloGasPK('Sevoflurano', pac, es_pbpk=True, fgf_lmin=1.0, fr_rpm=12.0, tv_ml=500.0)
    if farmaco == 'Propofol':
        return crear_pk_propofol_schnider(pac)
    if farmaco == 'Remifentanilo':
        return crear_pk_remifentanilo_minto(pac)
    try:
        m = MULTI_FARMACOS_META[farmaco]
        sex_str = 'Femenino' if pac.sexo == 'F' else 'Masculino'
        k10, k12, k21, k13, k31, ke0, v1, v2, v3 = get_pk_params(
            farmaco, m['pk_default'], m['ke0_default'], pac.peso, pac.talla, sex_str, pac.edad, True
        )
        ke0_ef = float(ke0) if (ke0 is not None and float(ke0) > 1e-4) else float(META_IV_OBJ[farmaco]['ke0_fb'])
        return ModeloPK(
            nombre=f"{farmaco} ({m['pk_default']})",
            v1=max(0.2, float(v1)), k10=max(1e-5, float(k10)),
            k12=max(0.0, float(k12)), k21=max(0.0, float(k21)),
            k13=max(0.0, float(k13)), k31=max(0.0, float(k31)),
            ke0=ke0_ef
        )
    except Exception:
        if farmaco == 'Fentanilo':
            return ModeloPK('Fentanilo (Shafer 1990)', v1=7.35, k10=0.0798, k12=0.4514, k21=0.102, k13=0.1895, k31=0.006, ke0=0.147)
        return ModeloPK('Ketamina (Kamp 2020)', v1=25.8, k10=0.069, k12=0.0814, k21=0.045, k13=0.0, k31=0.0, ke0=0.238)


@dataclass
class SuperficieGreco:
    nombre: str
    c50_p: float = 1.0
    c50_r: float = 1.0
    alpha: float = 0.0
    n: float = 1.0
    cp_min_seguro: float = 1.5
    tipo: str = 'greco'
    efecto_bouillon: str = 'Laringoscopia'
    clave_multi: str = ''
    edad_ref: float = 40.0
    cx_busq_max: float = 15.0
    es_indice: bool = False
    decrece_con_x: bool = False

    def probabilidad(self, cp: np.ndarray, cr: np.ndarray) -> np.ndarray:
        cp_a = np.maximum(0.0, np.asarray(cp, dtype=float))
        cr_a = np.maximum(0.0, np.asarray(cr, dtype=float))
        if self.tipo == 'multi':
            return np.asarray(evaluar_interaccion_multi(self.clave_multi, cp_a, cr_a, self.edad_ref), dtype=float)
        if self.tipo == 'despertar':
            return np.clip(np.asarray(MODELOS_DESPERTAR[self.clave_multi](cp_a, cr_a, self.edad_ref), dtype=float), 0.0, 100.0)
        if self.tipo == 'bouillon':
            return FarmacoMatematica.bouillon_2004_prob(cp_a, cr_a, efecto=self.efecto_bouillon, as_percent=True)
        if self.tipo == 'hannivoort_ptol':
            return FarmacoMatematica.hannivoort_2016_ptol(0.0, cp_a, cr_a, as_percent=True)
        if self.tipo == 'hamp_mac50':
            # Hamp 2018 solo publica la isobola MAC (50%): Ce_SEVO = 2.2 - 2.28 * Ce_KET / (758 + Ce_KET)
            mac50 = np.maximum(0.0, 2.2 - 2.28 * (cr_a / (758.0 + cr_a)))
            return np.where(mac50 > 1e-6, np.clip(50.0 * (cp_a / mac50), 0.0, 100.0), np.where(cp_a > 0.0, 100.0, 0.0))
        up = cp_a / self.c50_p
        ur = cr_a / self.c50_r
        u = up + ur + self.alpha * up * ur
        un = np.power(np.maximum(0.0, u), self.n)
        return (un / (1.0 + un)) * 100.0

    def cp_en_isobola(self, cr: np.ndarray, p_target: float) -> np.ndarray:
        cr_a = np.maximum(0.0, np.asarray(cr, dtype=float))
        if self.tipo in ('multi', 'despertar'):
            def _eval_s(xv, yv):
                if self.tipo == 'despertar':
                    return np.clip(np.asarray(MODELOS_DESPERTAR[self.clave_multi](xv, yv, self.edad_ref), dtype=float), 0.0, 100.0)
                return np.asarray(evaluar_interaccion_multi(self.clave_multi, xv, yv, self.edad_ref), dtype=float)
            tgt = float(p_target) if self.es_indice else float(p_target) * 100.0
            lo = np.zeros_like(cr_a, dtype=float)
            hi = np.full_like(cr_a, float(self.cx_busq_max), dtype=float)
            v_lo = _eval_s(lo, cr_a)
            v_hi = _eval_s(hi, cr_a)
            if self.decrece_con_x:
                valido = np.isfinite(v_lo) & np.isfinite(v_hi) & (v_lo >= tgt) & (v_hi <= tgt)
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    vm = _eval_s(mid, cr_a)
                    go_hi = vm > tgt
                    lo = np.where(go_hi, mid, lo)
                    hi = np.where(go_hi, hi, mid)
            else:
                valido = np.isfinite(v_lo) & np.isfinite(v_hi) & (v_lo <= tgt) & (v_hi >= tgt)
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    vm = _eval_s(mid, cr_a)
                    go_hi = vm < tgt
                    lo = np.where(go_hi, mid, lo)
                    hi = np.where(go_hi, hi, mid)
            return np.where(valido, 0.5 * (lo + hi), np.nan)
        if self.tipo == 'bouillon':
            cp = np.asarray(FarmacoMatematica.bouillon_2004_iso_cprop(cr_a, p_target, efecto=self.efecto_bouillon), dtype=float)
            return np.where(np.isfinite(cp) & (cp >= 0.0), cp, np.nan)
        if self.tipo == 'hannivoort_ptol':
            cp = np.asarray(FarmacoMatematica.hannivoort_2016_iso_cprop(0.0, cr_a, p_target), dtype=float)
            return np.where(np.isfinite(cp) & (cp >= 0.0), cp, np.nan)
        if self.tipo == 'hamp_mac50':
            if abs(float(p_target) - 0.50) > 1e-3:
                return np.full_like(cr_a, np.nan, dtype=float)
            cp = np.asarray(FarmacoMatematica.hamp_2018_iso_csevo(cr_a, 0.50), dtype=float)
            return np.where(np.isfinite(cp) & (cp >= 0.0), cp, np.nan)
        u_star = (p_target / (1.0 - p_target)) ** (1.0 / self.n)
        ur = cr_a / self.c50_r
        cp = self.c50_p * (u_star - ur) / (1.0 + self.alpha * ur)
        return np.where(cp >= 0.0, cp, np.nan)


# --- Pareja 1: Propofol + Remifentanilo (intacta) ---
MODELOS_INDUCCION: Dict[str, SuperficieGreco] = {
    'Probabilidad de Tolerar la Laringoscopia (Kern 2004)': SuperficieGreco(
        'Probabilidad de Tolerar la Laringoscopia (Kern 2004)', 5.60, 48.9, 33.2, 2.2, cp_min_seguro=1.8
    ),
    'Probabilidad de Tolerar la Laringoscopia (Bouillon 2004)': SuperficieGreco(
        'Probabilidad de Tolerar la Laringoscopia (Bouillon 2004)', cp_min_seguro=1.8, tipo='bouillon', efecto_bouillon='Laringoscopia'
    ),
    'Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)': SuperficieGreco(
        'Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)', cp_min_seguro=1.8, tipo='hannivoort_ptol'
    ),
    'Probabilidad de Perder la Conciencia (Bouillon 2004)': SuperficieGreco(
        'Probabilidad de Perder la Conciencia (Bouillon 2004)', cp_min_seguro=1.2, tipo='bouillon', efecto_bouillon='LOC'
    ),
    'Probabilidad de MOAA/S ≤ 1 (Johnson 2008)': SuperficieGreco(
        'Probabilidad de MOAA/S ≤ 1 (Johnson 2008)', 2.20, 33.1, 3.6, 5.0, cp_min_seguro=1.2
    ),
}

MODELOS_MANTENIMIENTO: Dict[str, SuperficieGreco] = {
    'Probabilidad de Tolerar el Estimulo Electrico (Kern 2004)': SuperficieGreco(
        'Probabilidad de Tolerar el Estimulo Electrico (Kern 2004)', 4.57, 21.3, 14.7, 6.0, cp_min_seguro=1.6
    ),
    'Probabilidad de Tolerar el Estimulo Mecanico (Kern 2004)': SuperficieGreco(
        'Probabilidad de Tolerar el Estimulo Mecanico (Kern 2004)', 4.16, 8.84, 8.2, 8.34, cp_min_seguro=1.6
    ),
    'Probabilidad de MOAA/S ≤ 3 (Kern 2004)': SuperficieGreco(
        'Probabilidad de MOAA/S ≤ 3 (Kern 2004)', 1.80, 12.5, 5.1, 3.76, cp_min_seguro=0.8
    ),
}

_PR_NSRI_HAN = SuperficieGreco(
    'Indice NSRI (Hannivoort 2016)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Remifentanilo — Indice NSRI (Hannivoort 2016)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
_PR_BIS_BOU = SuperficieGreco(
    'Indice BIS (Bouillon 2004)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Remifentanilo — Indice BIS (Bouillon 2004)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
_PR_BIS_JEL = SuperficieGreco(
    'Indice BIS (Jeleazcov 2008)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Remifentanilo — Indice BIS (Jeleazcov 2008)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
_PR_PSI_KUI = SuperficieGreco(
    'Indice PSI-2 (Kuizenga 2019)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Remifentanilo — Indice PSI-2 (Kuizenga 2019)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
MODELOS_INDUCCION[_PR_NSRI_HAN.nombre] = _PR_NSRI_HAN
MODELOS_MANTENIMIENTO[_PR_BIS_BOU.nombre] = _PR_BIS_BOU
MODELOS_MANTENIMIENTO[_PR_BIS_JEL.nombre] = _PR_BIS_JEL
MODELOS_MANTENIMIENTO[_PR_PSI_KUI.nombre] = _PR_PSI_KUI
MODELOS_MANTENIMIENTO[_PR_NSRI_HAN.nombre] = _PR_NSRI_HAN

SUPERFICIES_PR: Dict[str, SuperficieGreco] = {**MODELOS_INDUCCION, **MODELOS_MANTENIMIENTO}

# --- Pareja 2: Propofol + Fentanilo ---
_PF_LOC_SMITH = SuperficieGreco(
    'Probabilidad de Perder la Conciencia (Smith 1994 / Edad)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de Perder la Conciencia (Smith 1994 / Edad)', cx_busq_max=15.0
)
_PF_LMA_WANG = SuperficieGreco(
    'Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)', cx_busq_max=15.0
)
_PF_NOMOV_SMITH = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Somatica (Smith 1994)',
    cp_min_seguro=1.2, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de Tolerar la Nocicepcion Somatica (Smith 1994)', cx_busq_max=15.0
)
_PF_NOMOV_KAZ = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Somatica (Kazama 1998)',
    cp_min_seguro=1.2, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de Tolerar la Nocicepcion Somatica (Kazama 1998)', cx_busq_max=15.0
)
_PF_NOPAS_KAZ = SuperficieGreco(
    'Probabilidad de No ↑ PAS 15% (Kazama 1998)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de No ↑ PAS 15% (Kazama 1998)', cx_busq_max=18.0
)
_PF_BIS_JEL = SuperficieGreco(
    'Indice BIS (Jeleazcov 2008)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Fentanilo — Indice BIS (Jeleazcov 2008)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
_PF_BIS_WIC = SuperficieGreco(
    'Indice BIS (Wiczling 2016)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Fentanilo — Indice BIS (Wiczling 2016)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
_PF_BIS_BIE = SuperficieGreco(
    'Indice BIS (Bienert 2020)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Fentanilo — Indice BIS (Bienert 2020)',
    cx_busq_max=15.0, es_indice=True, decrece_con_x=True
)
_PF_DPAS15_KAZ = SuperficieGreco(
    'Probabilidad de ↓ PAS 15% (Kazama 1998)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de ↓ PAS 15% (Kazama 1998)', cx_busq_max=18.0
)
_PF_DPAS30_KAZ = SuperficieGreco(
    'Probabilidad de ↓ PAS 30% (Kazama 1998)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de ↓ PAS 30% (Kazama 1998)', cx_busq_max=18.0
)
_PF_DPAS40_KAZ = SuperficieGreco(
    'Probabilidad de ↓ PAS 40% (Kazama 1998)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de ↓ PAS 40% (Kazama 1998)', cx_busq_max=20.0
)
_PF_DFC15_KAZ = SuperficieGreco(
    'Probabilidad de ↓ FC 15% (Kazama 1998)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de ↓ FC 15% (Kazama 1998)', cx_busq_max=18.0
)
_PF_DFC30_KAZ = SuperficieGreco(
    'Probabilidad de ↓ FC 30% (Kazama 1998)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Fentanilo — Probabilidad de ↓ FC 30% (Kazama 1998)', cx_busq_max=20.0
)

# --- Pareja 3: Propofol + Ketamina ---
_PK_LOC_HUI = SuperficieGreco(
    'Probabilidad de Perder la Conciencia (Hui 1995)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Ketamina — Probabilidad de Perder la Conciencia (Hui 1995)', cx_busq_max=15.0
)
_PK_CHWSS_COULTER = SuperficieGreco(
    'Probabilidad de Perder la Conciencia (CHWSS ≤ 2) (Coulter 2014)',
    cp_min_seguro=0.5, tipo='multi', clave_multi='Propofol + Ketamina — Probabilidad de Perder la Conciencia (CHWSS ≤ 2) (Coulter 2014)', cx_busq_max=15.0
)
_PK_ELEC_HUI = SuperficieGreco(
    'Probabilidad de Tolerar el Estimulo Electrico (Hui 1995)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Ketamina — Probabilidad de Tolerar el Estimulo Electrico (Hui 1995)', cx_busq_max=15.0
)
_PK_ELEC_COULTER = SuperficieGreco(
    'Probabilidad de Tolerar el Estimulo Electrico (Coulter 2014)',
    cp_min_seguro=0.8, tipo='multi', clave_multi='Propofol + Ketamina — Probabilidad de Tolerar el Estimulo Electrico (Coulter 2014)', cx_busq_max=15.0
)
_PK_VISC_SHEN = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Visceral (Shen 2026)',
    cp_min_seguro=1.0, tipo='multi', clave_multi='Propofol + Ketamina — Probabilidad de Tolerar la Nocicepcion Visceral (Shen 2026)', cx_busq_max=15.0
)

# --- Pareja 4: Remifentanilo + Ketamina ---
_RK_VENT_JONK = SuperficieGreco(
    'Probabilidad de Conservar la Ventilación Minuto (Jonkman 2018)',
    cp_min_seguro=0.3, tipo='multi', clave_multi='Remifentanilo + Ketamina — Probabilidad de Conservar la Ventilación Minuto (Jonkman 2018)',
    cx_busq_max=12.0, decrece_con_x=True
)

# --- Pareja 5: Remifentanilo + Fentanilo ---
_RF_BIS_JEL = SuperficieGreco(
    'Indice BIS (Jeleazcov 2008)',
    cp_min_seguro=0.3, tipo='multi', clave_multi='Remifentanilo + Fentanilo — Indice BIS (Jeleazcov 2008)',
    cx_busq_max=20.0, es_indice=True, decrece_con_x=True
)

# --- Pareja 6: Sevoflurano + Remifentanilo ---
_SR_LAR_MAN = SuperficieGreco(
    'Probabilidad de Tolerar la Laringoscopia (Manyam 2006)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de Tolerar la Laringoscopia (Manyam 2006)',
    cx_busq_max=6.0
)
_SR_PTOL_HAN = SuperficieGreco(
    'Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)',
    cx_busq_max=6.0
)
_SR_MO1_MAN = SuperficieGreco(
    'Probabilidad de MOAA/S ≤ 1 (Manyam 2006)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de MOAA/S ≤ 1 (Manyam 2006)',
    cx_busq_max=6.0
)
_SR_MO1_JOH = SuperficieGreco(
    'Probabilidad de MOAA/S ≤ 1 (Johnson 2010)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de MOAA/S ≤ 1 (Johnson 2010)',
    cx_busq_max=6.0
)
_SR_ELE_MAN = SuperficieGreco(
    'Probabilidad de Tolerar el Estimulo Electrico (Manyam 2006)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de Tolerar el Estimulo Electrico (Manyam 2006)',
    cx_busq_max=6.0
)
_SR_MEC_MAN = SuperficieGreco(
    'Probabilidad de Tolerar el Estimulo Mecanico (Manyam 2006)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de Tolerar el Estimulo Mecanico (Manyam 2006)',
    cx_busq_max=6.0
)
_SR_MEC_JOH = SuperficieGreco(
    'Probabilidad de Tolerar el Estimulo Mecanico (Johnson 2010)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de Tolerar el Estimulo Mecanico (Johnson 2010)',
    cx_busq_max=6.0
)
_SR_TER_MAN = SuperficieGreco(
    'Probabilidad de Tolerar el Estimulo Termico (Manyam 2006)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Probabilidad de Tolerar el Estimulo Termico (Manyam 2006)',
    cx_busq_max=6.0
)
_SR_NSRI_HAN = SuperficieGreco(
    'Indice NSRI (Hannivoort 2016)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice NSRI (Hannivoort 2016)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_BIS_MAN = SuperficieGreco(
    'Indice BIS (Manyam 2007)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice BIS (Manyam 2007)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_BIS_PRE_HEY = SuperficieGreco(
    'Indice BIS pre-Laringoscopia (Heyse 2014)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice BIS pre-Laringoscopia (Heyse 2014)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_BIS_POS_HEY = SuperficieGreco(
    'Indice BIS post-Laringoscopia (Heyse 2014)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice BIS post-Laringoscopia (Heyse 2014)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_SE_PRE_HEY = SuperficieGreco(
    'Indice SE pre-Laringoscopia (Heyse 2014)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice SE pre-Laringoscopia (Heyse 2014)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_SE_POS_HEY = SuperficieGreco(
    'Indice SE post-Laringoscopia (Heyse 2014)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice SE post-Laringoscopia (Heyse 2014)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_RE_PRE_HEY = SuperficieGreco(
    'Indice RE pre-Laringoscopia (Heyse 2014)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice RE pre-Laringoscopia (Heyse 2014)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_RE_POS_HEY = SuperficieGreco(
    'Indice RE post-Laringoscopia (Heyse 2014)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice RE post-Laringoscopia (Heyse 2014)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)
_SR_PSI_KUI = SuperficieGreco(
    'Indice PSI-2 (Kuizenga 2019)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Remifentanilo — Indice PSI-2 (Kuizenga 2019)',
    cx_busq_max=6.0, es_indice=True, decrece_con_x=True
)

# --- Pareja 7: Sevoflurano + Fentanilo ---
_SF_LOC_KAT = SuperficieGreco(
    'Probabilidad de Perder la Conciencia (Katoh 1998)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de Perder la Conciencia (Katoh 1998)',
    cx_busq_max=6.0
)
_SF_LMA_WAN = SuperficieGreco(
    'Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    cx_busq_max=6.0
)
_SF_NOMOV_K98 = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Somatica (Katoh 1998)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de Tolerar la Nocicepcion Somatica (Katoh 1998)',
    cx_busq_max=6.0
)
_SF_NOMOV_VER = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Somatica (Vereecke 2013)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de Tolerar la Nocicepcion Somatica (Vereecke 2013)',
    cx_busq_max=6.0
)
_SF_NOMOV_K99 = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Somatica (Katoh 1999)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de Tolerar la Nocicepcion Somatica (Katoh 1999)',
    cx_busq_max=6.0
)
_SF_ADR_VER = SuperficieGreco(
    'Probabilidad de No ↑ FC 15% / ↑ PAS 15% (Vereecke 2013)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de No ↑ FC 15% / ↑ PAS 15% (Vereecke 2013)',
    cx_busq_max=6.0
)
_SF_ADR_K99 = SuperficieGreco(
    'Probabilidad de No ↑ FC 15% / ↑ MAP 15% (Katoh 1999)',
    cp_min_seguro=0.2, tipo='multi', clave_multi='Sevoflurano + Fentanilo — Probabilidad de No ↑ FC 15% / ↑ MAP 15% (Katoh 1999)',
    cx_busq_max=6.0
)

# --- Pareja 8: Propofol + Sevoflurano ---
_PS_PTOL_HAN = SuperficieGreco(
    'Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)',
    cp_min_seguro=0.5, tipo='multi', clave_multi='Propofol + Sevoflurano — Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)',
    cx_busq_max=10.0
)
_PS_LMA_WAN = SuperficieGreco(
    'Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    cp_min_seguro=0.5, tipo='multi', clave_multi='Propofol + Sevoflurano — Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    cx_busq_max=10.0
)
_PS_NSRI_HAN = SuperficieGreco(
    'Indice NSRI (Hannivoort 2016)',
    cp_min_seguro=0.5, tipo='multi', clave_multi='Propofol + Sevoflurano — Indice NSRI (Hannivoort 2016)',
    cx_busq_max=10.0, es_indice=True, decrece_con_x=True
)

# --- Pareja 9: Sevoflurano + Ketamina (solo isobola MAC 50% publicada: Hamp 2018) ---
_SK_MAC_HAMP = SuperficieGreco(
    'Probabilidad de Tolerar la Nocicepcion Somatica (Hamp 2018)',
    cp_min_seguro=0.2, tipo='hamp_mac50', cx_busq_max=6.0
)


def _prob_recuperacion_bouillon_2004(c_prop: np.ndarray, c_remi: np.ndarray, edad: float = 40.0) -> np.ndarray:
    """Recuperacion de conciencia (1 - P_LOC) segun modelo jerarquico Bouillon 2004."""
    c50_remi, c50_prop, gamma_remi, gamma_prop, i_pre = 1.07, 8.04, 0.97, 5.1, 0.60
    cp = np.clip(c_prop, 1e-6, None)
    cr = np.clip(c_remi, 1e-6, None)
    num_r = cr ** gamma_remi
    den_r = num_r + (c50_remi * i_pre) ** gamma_remi
    i_post = i_pre * (1.0 - (num_r / den_r))
    c50_ef = c50_prop * i_post
    num_p = cp ** gamma_prop
    p_loc = (num_p / (num_p + (c50_ef ** gamma_prop))) * 100.0
    return 100.0 - p_loc


_GRECO_JOHNSON_2008 = SuperficieGreco('Johnson 2008', 2.20, 33.1, 3.6, 5.0)
_GRECO_KERN_2004 = SuperficieGreco('Kern 2004', 1.80, 12.5, 5.1, 3.76)

MODELOS_DESPERTAR = {
    'Probabilidad de Recuperar la Conciencia (Bouillon 2004)': _prob_recuperacion_bouillon_2004,
    'Probabilidad de MOAA/S ≥ 2 (Johnson 2008)':              lambda cp, cr, edad=40.0: 100.0 - _GRECO_JOHNSON_2008.probabilidad(cp, cr),
    'Probabilidad de MOAA/S ≥ 4 (Kern 2004)':                 lambda cp, cr, edad=40.0: 100.0 - _GRECO_KERN_2004.probabilidad(cp, cr),
    'Probabilidad de Recuperar la Conciencia (Smith 1994 / Edad)': lambda cp, cf, edad=40.0: 100.0 - np.asarray(evaluar_interaccion_multi('Propofol + Fentanilo — Probabilidad de Perder la Conciencia (Smith 1994 / Edad)', cp, cf, edad), dtype=float),
    'Probabilidad de Recuperar la Conciencia (Hui 1995)':      lambda cp, ck, edad=40.0: 100.0 - np.asarray(evaluar_interaccion_multi('Propofol + Ketamina — Probabilidad de Perder la Conciencia (Hui 1995)', cp, ck, edad), dtype=float),
    'Probabilidad de Recuperar la Conciencia (CHWSS ≥ 3) (Coulter 2014)': lambda cp, ck, edad=40.0: np.asarray(evaluar_interaccion_multi('Propofol + Ketamina — Probabilidad de Recuperar la Conciencia (CHWSS ≥ 3) (Coulter 2014)', cp, ck, edad), dtype=float),
    'Probabilidad de MOAA/S ≥ 4 (Manyam 2006)': lambda cs, cr, edad=40.0: np.clip(
        np.asarray(evaluar_interaccion_multi('Sevoflurano + Remifentanilo — Probabilidad de MOAA/S ≥ 4 (Manyam 2006)', cs, cr, edad), dtype=float), 0.0, 100.0
    ),
    'Probabilidad de MOAA/S ≥ 2 (Johnson 2010)': lambda cs, cr, edad=40.0: np.clip(
        np.asarray(evaluar_interaccion_multi('Sevoflurano + Remifentanilo — Probabilidad de MOAA/S ≥ 2 (Johnson 2010)', cs, cr, edad), dtype=float), 0.0, 100.0
    ),
    'Probabilidad de Recuperar la Conciencia (Katoh 1998)': lambda cs, cf, edad=40.0: np.clip(100.0 - _SF_LOC_KAT.probabilidad(cs, cf), 0.0, 100.0),
}

PAREJAS_OBJETIVO_IV: Dict[Tuple[str, str], Dict[str, object]] = {
    ('Propofol', 'Remifentanilo'): {
        'fx': 'Propofol', 'fy': 'Remifentanilo', 'etiqueta_balance': 'Opioide (%):',
        'modelos_ind': MODELOS_INDUCCION,
        'modelos_mant': MODELOS_MANTENIMIENTO,
        'modelos_desp': [
            'Probabilidad de Recuperar la Conciencia (Bouillon 2004)',
            'Probabilidad de MOAA/S ≥ 2 (Johnson 2008)',
            'Probabilidad de MOAA/S ≥ 4 (Kern 2004)',
            'Indice BIS (Bouillon 2004)',
            'Indice BIS (Jeleazcov 2008)',
            'Indice PSI-2 (Kuizenga 2019)',
            'Indice NSRI (Hannivoort 2016)',
        ],
        'estrategias_desp': [
            'Suspender ambos (Propo = 0, Remi = 0)',
            'Extubacion despierto (Propo = 0, Remi titulado)',
        ],
        'titulado_desp': 'Remifentanilo',
        'es_indice': False, 'meta_def': 95.0, 'meta_min': 50.0, 'meta_max': 99.0,
        'peeg_modo': 'PR',
    },
    ('Propofol', 'Fentanilo'): {
        'fx': 'Propofol', 'fy': 'Fentanilo', 'etiqueta_balance': 'Opioide (%):',
        'modelos_ind': {
            _PF_LOC_SMITH.nombre: _PF_LOC_SMITH,
            _PF_LMA_WANG.nombre: _PF_LMA_WANG,
            _PF_NOPAS_KAZ.nombre: _PF_NOPAS_KAZ,
            _PF_NOMOV_SMITH.nombre: _PF_NOMOV_SMITH,
            _PF_NOMOV_KAZ.nombre: _PF_NOMOV_KAZ,
        },
        'modelos_mant': {
            _PF_NOPAS_KAZ.nombre: _PF_NOPAS_KAZ,
            _PF_NOMOV_SMITH.nombre: _PF_NOMOV_SMITH,
            _PF_NOMOV_KAZ.nombre: _PF_NOMOV_KAZ,
            _PF_BIS_JEL.nombre: _PF_BIS_JEL,
            _PF_BIS_WIC.nombre: _PF_BIS_WIC,
            _PF_BIS_BIE.nombre: _PF_BIS_BIE,
            _PF_DPAS15_KAZ.nombre: _PF_DPAS15_KAZ,
            _PF_DPAS30_KAZ.nombre: _PF_DPAS30_KAZ,
            _PF_DPAS40_KAZ.nombre: _PF_DPAS40_KAZ,
            _PF_DFC15_KAZ.nombre: _PF_DFC15_KAZ,
            _PF_DFC30_KAZ.nombre: _PF_DFC30_KAZ,
        },
        'modelos_desp': [
            'Probabilidad de Recuperar la Conciencia (Smith 1994 / Edad)',
            'Indice BIS (Jeleazcov 2008)',
            'Indice BIS (Wiczling 2016)',
            'Indice BIS (Bienert 2020)',
        ],
        'estrategias_desp': [
            'Suspender ambos (Propofol = 0, Fentanilo = 0)',
            'Extubacion despierto (Propofol = 0, Fentanilo titulado)',
        ],
        'titulado_desp': 'Fentanilo',
        'es_indice': False, 'meta_def': 85.0, 'meta_min': 50.0, 'meta_max': 99.0,
        'peeg_modo': 'PF',
    },
    ('Propofol', 'Ketamina'): {
        'fx': 'Propofol', 'fy': 'Ketamina', 'etiqueta_balance': 'Ketamina (%):',
        'modelos_ind': {
            _PK_LOC_HUI.nombre: _PK_LOC_HUI,
            _PK_CHWSS_COULTER.nombre: _PK_CHWSS_COULTER,
            _PK_ELEC_HUI.nombre: _PK_ELEC_HUI,
            _PK_VISC_SHEN.nombre: _PK_VISC_SHEN,
            _PK_ELEC_COULTER.nombre: _PK_ELEC_COULTER,
        },
        'modelos_mant': {
            _PK_ELEC_COULTER.nombre: _PK_ELEC_COULTER,
            _PK_ELEC_HUI.nombre: _PK_ELEC_HUI,
            _PK_VISC_SHEN.nombre: _PK_VISC_SHEN,
        },
        'modelos_desp': [
            'Probabilidad de Recuperar la Conciencia (Hui 1995)',
            'Probabilidad de Recuperar la Conciencia (CHWSS ≥ 3) (Coulter 2014)',
        ],
        'estrategias_desp': [
            'Suspender ambos (Propofol = 0, Ketamina = 0)',
            'Extubacion despierto (Propofol = 0, Ketamina titulada)',
        ],
        'titulado_desp': 'Ketamina',
        'es_indice': False, 'meta_def': 95.0, 'meta_min': 50.0, 'meta_max': 99.0,
        'peeg_modo': None,
    },
    ('Remifentanilo', 'Ketamina'): {
        'fx': 'Remifentanilo', 'fy': 'Ketamina', 'etiqueta_balance': 'Ketamina (%):',
        'modelos_ind': {_RK_VENT_JONK.nombre: _RK_VENT_JONK},
        'modelos_mant': {_RK_VENT_JONK.nombre: _RK_VENT_JONK},
        'modelos_desp': [],
        'estrategias_desp': [
            'Suspender ambos (Remi = 0, Ketamina = 0)',
            'Extubacion despierto (Ketamina = 0, Remi titulado)',
        ],
        'titulado_desp': 'Remifentanilo',
        'es_indice': False, 'meta_def': 80.0, 'meta_min': 50.0, 'meta_max': 95.0,
        'peeg_modo': None,
    },
    ('Remifentanilo', 'Fentanilo'): {
        'fx': 'Remifentanilo', 'fy': 'Fentanilo', 'etiqueta_balance': 'Fentanilo (%):',
        'modelos_ind': {_RF_BIS_JEL.nombre: _RF_BIS_JEL},
        'modelos_mant': {_RF_BIS_JEL.nombre: _RF_BIS_JEL},
        'modelos_desp': [],
        'estrategias_desp': [
            'Suspender ambos (Remi = 0, Fentanilo = 0)',
            'Extubacion despierto (Fentanilo = 0, Remi titulado)',
        ],
        'titulado_desp': 'Remifentanilo',
        'es_indice': True, 'meta_def': 60.0, 'meta_min': 45.0, 'meta_max': 85.0,
        'peeg_modo': None,
    },
    ('Sevoflurano', 'Remifentanilo'): {
        'fx': 'Sevoflurano', 'fy': 'Remifentanilo', 'etiqueta_balance': 'Opioide (%):',
        'modelos_ind': {
            _SR_LAR_MAN.nombre: _SR_LAR_MAN,
            _SR_PTOL_HAN.nombre: _SR_PTOL_HAN,
            _SR_MO1_MAN.nombre: _SR_MO1_MAN,
            _SR_MO1_JOH.nombre: _SR_MO1_JOH,
            _SR_NSRI_HAN.nombre: _SR_NSRI_HAN,
        },
        'modelos_mant': {
            _SR_MO1_MAN.nombre: _SR_MO1_MAN,
            _SR_MO1_JOH.nombre: _SR_MO1_JOH,
            _SR_ELE_MAN.nombre: _SR_ELE_MAN,
            _SR_MEC_MAN.nombre: _SR_MEC_MAN,
            _SR_MEC_JOH.nombre: _SR_MEC_JOH,
            _SR_TER_MAN.nombre: _SR_TER_MAN,
            _SR_BIS_MAN.nombre: _SR_BIS_MAN,
            _SR_BIS_PRE_HEY.nombre: _SR_BIS_PRE_HEY,
            _SR_BIS_POS_HEY.nombre: _SR_BIS_POS_HEY,
            _SR_SE_PRE_HEY.nombre: _SR_SE_PRE_HEY,
            _SR_SE_POS_HEY.nombre: _SR_SE_POS_HEY,
            _SR_RE_PRE_HEY.nombre: _SR_RE_PRE_HEY,
            _SR_RE_POS_HEY.nombre: _SR_RE_POS_HEY,
            _SR_PSI_KUI.nombre: _SR_PSI_KUI,
            _SR_NSRI_HAN.nombre: _SR_NSRI_HAN,
        },
        'modelos_desp': [
            'Probabilidad de MOAA/S ≥ 4 (Manyam 2006)',
            'Probabilidad de MOAA/S ≥ 2 (Johnson 2010)',
            'Indice BIS (Manyam 2007)',
            'Indice BIS pre-Laringoscopia (Heyse 2014)',
            'Indice BIS post-Laringoscopia (Heyse 2014)',
            'Indice SE pre-Laringoscopia (Heyse 2014)',
            'Indice SE post-Laringoscopia (Heyse 2014)',
            'Indice RE pre-Laringoscopia (Heyse 2014)',
            'Indice RE post-Laringoscopia (Heyse 2014)',
            'Indice PSI-2 (Kuizenga 2019)',
            'Indice NSRI (Hannivoort 2016)',
        ],
        'estrategias_desp': [
            'Suspender ambos (Sevo = 0, Remi = 0)',
            'Extubacion despierto (Sevo = 0, Remi titulado)',
        ],
        'titulado_desp': 'Remifentanilo',
        'es_indice': False, 'meta_def': 95.0, 'meta_min': 50.0, 'meta_max': 99.0,
        'peeg_modo': 'SR',
    },
    ('Sevoflurano', 'Fentanilo'): {
        'fx': 'Sevoflurano', 'fy': 'Fentanilo', 'etiqueta_balance': 'Opioide (%):',
        'modelos_ind': {
            _SF_ADR_K99.nombre: _SF_ADR_K99,
            _SF_ADR_VER.nombre: _SF_ADR_VER,
            _SF_LOC_KAT.nombre: _SF_LOC_KAT,
            _SF_LMA_WAN.nombre: _SF_LMA_WAN,
            _SF_NOMOV_K98.nombre: _SF_NOMOV_K98,
            _SF_NOMOV_K99.nombre: _SF_NOMOV_K99,
            _SF_NOMOV_VER.nombre: _SF_NOMOV_VER,
        },
        'modelos_mant': {
            _SF_ADR_K99.nombre: _SF_ADR_K99,
            _SF_ADR_VER.nombre: _SF_ADR_VER,
            _SF_NOMOV_K98.nombre: _SF_NOMOV_K98,
            _SF_NOMOV_K99.nombre: _SF_NOMOV_K99,
            _SF_NOMOV_VER.nombre: _SF_NOMOV_VER,
        },
        'modelos_desp': [
            'Probabilidad de Recuperar la Conciencia (Katoh 1998)',
        ],
        'estrategias_desp': [
            'Suspender ambos (Sevo = 0, Fentanilo = 0)',
            'Extubacion despierto (Sevo = 0, Fentanilo titulado)',
        ],
        'titulado_desp': 'Fentanilo',
        'es_indice': False, 'meta_def': 95.0, 'meta_min': 50.0, 'meta_max': 99.0,
        'peeg_modo': None,
    },
    ('Propofol', 'Sevoflurano'): {
        'fx': 'Propofol', 'fy': 'Sevoflurano', 'etiqueta_balance': 'Sevoflurano (%):',
        'modelos_ind': {
            _PS_NSRI_HAN.nombre: _PS_NSRI_HAN,
            _PS_PTOL_HAN.nombre: _PS_PTOL_HAN,
            _PS_LMA_WAN.nombre: _PS_LMA_WAN,
        },
        'modelos_mant': {
            _PS_PTOL_HAN.nombre: _PS_PTOL_HAN,
            _PS_LMA_WAN.nombre: _PS_LMA_WAN,
            _PS_NSRI_HAN.nombre: _PS_NSRI_HAN,
        },
        'modelos_desp': [
            'Indice NSRI (Hannivoort 2016)',
        ],
        'estrategias_desp': [
            'Suspender ambos (Propofol = 0, Sevoflurano = 0)',
            'Extubacion despierto (Sevo = 0, Propofol titulado)',
        ],
        'titulado_desp': 'Propofol',
        'es_indice': False, 'meta_def': 95.0, 'meta_min': 50.0, 'meta_max': 99.0,
        'peeg_modo': 'PS',
    },
    ('Sevoflurano', 'Ketamina'): {
        'fx': 'Sevoflurano', 'fy': 'Ketamina', 'etiqueta_balance': 'Ketamina (%):',
        'modelos_ind': {
            _SK_MAC_HAMP.nombre: _SK_MAC_HAMP,
        },
        'modelos_mant': {
            _SK_MAC_HAMP.nombre: _SK_MAC_HAMP,
        },
        'modelos_desp': [],
        'estrategias_desp': [
            'Suspender ambos (Sevo = 0, Ketamina = 0)',
            'Extubacion despierto (Sevo = 0, Ketamina titulada)',
        ],
        'titulado_desp': 'Ketamina',
        'es_indice': False, 'meta_def': 50.0, 'meta_min': 50.0, 'meta_max': 50.0,
        'peeg_modo': None,
    },
}

TODAS_SUPERFICIES_OBJ: Dict[str, SuperficieGreco] = {}
for _cfg_par in PAREJAS_OBJETIVO_IV.values():
    TODAS_SUPERFICIES_OBJ.update(_cfg_par['modelos_ind'])
    TODAS_SUPERFICIES_OBJ.update(_cfg_par['modelos_mant'])

_CE_EXTUB_CFG: Dict[str, Tuple[str, float, float, float, float]] = {
    'Remifentanilo': ('Ce Remi extubación (ng/mL):', 0.5, 4.0, 0.1, 2.5),
    'Fentanilo': ('Ce Fentanilo extubación (ng/mL):', 0.2, 3.0, 0.1, 1.0),
    'Ketamina': ('Ce Ketamina extubación (ng/mL):', 50.0, 300.0, 5.0, 100.0),
    'Propofol': ('Ce Propofol extubación (ug/mL):', 0.3, 3.0, 0.1, 1.0),
}

def _configurar_slider_ce_extub(w_sl, farmaco_tit: Optional[str]):
    lbl, mn, mx, stp, vdef = _CE_EXTUB_CFG.get(str(farmaco_tit or 'Remifentanilo'), _CE_EXTUB_CFG['Remifentanilo'])
    if getattr(w_sl, 'description', None) != lbl:
        w_sl.description = lbl
        if float(mn) > float(w_sl.max):
            w_sl.max = float(mx)
            w_sl.min = float(mn)
        else:
            w_sl.min = float(mn)
            w_sl.max = float(mx)
        w_sl.step = float(stp)
        w_sl.value = float(vdef)


def _detectar_pareja_iv_activa(activos: List[str]) -> Optional[Tuple[str, str]]:
    """Devuelve la pareja 2F soportada si los farmacos marcados coinciden con un modelo 2F."""
    s_act = set(activos)
    if len(s_act) != 2:
        return None
    for par in PAREJAS_OBJETIVO_IV.keys():
        if set(par) == s_act:
            return par
    return None


def _detectar_triplete_activo(activos: List[str]) -> Optional[Tuple[str, str, str]]:
    """Devuelve el triplete 3F soportado si los farmacos marcados coinciden con un modelo 3F."""
    s_act = set(activos)
    if len(s_act) != 3:
        return None
    for tri in TRIPLETES_OBJETIVO.keys():
        if set(tri) == s_act:
            return tri
    return None


def _nombre_corto_objetivo(nombre: str) -> str:
    s = nombre.replace('Probabilidad de ', '')
    return s.split(' (')[0] if ' (' in s else s


def _nombre_corto_despertar(nombre: str) -> str:
    if 'Bouillon' in nombre:
        return 'ROC Bouillon 2004'
    if 'Johnson' in nombre:
        return 'MOAA/S >= 2 (Johnson 2008)'
    if 'Kern' in nombre:
        return 'MOAA/S >= 4 (Kern 2004)'
    if 'Smith' in nombre:
        return 'ROC Smith 1994'
    if 'Hui' in nombre:
        return 'ROC Hui 1995'
    if 'Coulter' in nombre:
        return 'CHWSS >= 3 (Coulter 2014)'
    if 'Manyam' in nombre:
        return 'MOAA/S >= 4 (Manyam 2006)'
    if 'Johnson 2010' in nombre:
        return 'MOAA/S >= 2 (Johnson 2010)'
    if 'Katoh' in nombre:
        return 'ROC Katoh 1998'
    if 'Hannivoort' in nombre:
        return '1 - PTOL (Hannivoort 2016)'
    return nombre.split(' (')[0]


def _isobola_despertar(modelo_despertar: str, cr: np.ndarray, p_desp: float, edad: float = 40.0,
                       fx: str = 'Propofol', fy: str = 'Remifentanilo') -> np.ndarray:
    """Devuelve Ce farmaco X para la isobola de despertar p_desp (ej. 0.50 o 0.80) o umbral de indice."""
    if str(modelo_despertar).startswith('Indice '):
        _pc = PAREJAS_OBJETIVO_IV.get((fx, fy), {})
        _sup_i = _pc.get('modelos_mant', {}).get(modelo_despertar) or _pc.get('modelos_ind', {}).get(modelo_despertar)
        if _sup_i is not None:
            _sup_i.edad_ref = float(edad)
            _u_lo = 50.0 if ('PSI' in str(modelo_despertar) or 'NSRI' in str(modelo_despertar)) else 60.0
            _val = _u_lo if float(p_desp) < 0.65 else 80.0
            return _sup_i.cp_en_isobola(cr, _val)
        return np.full_like(np.asarray(cr, dtype=float), np.nan)
    p_sed = 1.0 - p_desp
    if 'Manyam' in modelo_despertar:
        return _SR_MO1_MAN.cp_en_isobola(cr, p_sed)
    if 'Johnson 2010' in modelo_despertar:
        return _SR_MO1_JOH.cp_en_isobola(cr, p_sed)
    if 'Katoh' in modelo_despertar:
        return _SF_LOC_KAT.cp_en_isobola(cr, p_sed)
    if 'Hannivoort' in modelo_despertar:
        return _PS_PTOL_HAN.cp_en_isobola(cr, p_sed)
    if 'Johnson' in modelo_despertar:
        return _GRECO_JOHNSON_2008.cp_en_isobola(cr, p_sed)
    if 'Kern' in modelo_despertar:
        return _GRECO_KERN_2004.cp_en_isobola(cr, p_sed)
    if 'Smith' in modelo_despertar:
        _PF_LOC_SMITH.edad_ref = edad
        return _PF_LOC_SMITH.cp_en_isobola(cr, p_sed)
    if 'Hui' in modelo_despertar:
        return _PK_LOC_HUI.cp_en_isobola(cr, p_sed)
    if 'Coulter' in modelo_despertar:
        return _PK_CHWSS_COULTER.cp_en_isobola(cr, p_sed)
    # Bouillon 2004 jerarquico (recuperacion = 1 - P_LOC)
    c50_remi, c50_prop, gamma_remi, gamma_prop, i_pre = 1.07, 8.04, 0.97, 5.1, 0.60
    cr_pos = np.clip(cr, 1e-6, None)
    num_r = cr_pos ** gamma_remi
    den_r = num_r + (c50_remi * i_pre) ** gamma_remi
    i_post = i_pre * (1.0 - (num_r / den_r))
    c50_ef = c50_prop * i_post
    return c50_ef * ((p_sed / p_desp) ** (1.0 / gamma_prop))

# Unidades clinicas de velocidad de infusion (compatibilidad PR):
UNIDADES_PROPOFOL = {
    'mg/kg/h':               (lambda peso: 60.0 / peso,   0.01, 2),
    'ug/kg/min':             (lambda peso: 1000.0 / peso, 5.0,  0),
    'mg/h':                  (lambda peso: 60.0,          10.0, 0),
    'mL/h (1% - 10 mg/mL)':  (lambda peso: 6.0,           0.5,  1),
    'mL/h (2% - 20 mg/mL)':  (lambda peso: 3.0,           0.5,  1),
}

UNIDADES_REMIFENTANILO = {
    'ug/kg/min':             (lambda peso: 1.0 / peso,    0.01, 2),
    'ug/kg/h':               (lambda peso: 60.0 / peso,   0.5,  1),
    'ug/min':                (lambda peso: 1.0,           0.01, 2),
    'mL/h (50 ug/mL)':       (lambda peso: 60.0 / 50.0,   0.5,  1),
    'mL/h (20 ug/mL)':       (lambda peso: 60.0 / 20.0,   0.5,  1),
}



# =============================================================================
# 4. CONFIGURACIÓN Y SOLVER CAUSAL (TIPO iTIVA) DE "OBJETIVO DE INTERACCIÓN"
# =============================================================================
@dataclass
class ConfigPlan:
    p_target: float = 0.95              # Probabilidad objetivo Fase 1 (0.50..0.99) o valor BIS si es_indice=True
    t_llegada_min: float = 5.0          # Tiempo deseado para alcanzar la meta (min)
    pct_opioide: float = 55.0           # 0% = mas farmaco X, 100% = mas farmaco Y sobre la isobola
    # Escalones maximos y unidades elegidas (sin bolos)
    n_inf_prop: int = 8                 # 1 a 10 escalones causales farmaco X
    n_inf_remi: int = 4                 # 1 a 10 escalones causales farmaco Y
    unidad_prop: str = 'ml/h'
    unidad_remi: str = 'ml/h'
    # Limites de seguridad por farmaco (carga inicial + tope estricto de sobretiro plasmatico)
    sobretiro_cp_pct: float = 40.0      # Respaldo global si no se define por farmaco
    sobretiro_cp_pct_prop: Optional[float] = None
    sobretiro_cp_pct_remi: Optional[float] = None
    max_tasa_prop_mg_kg_h: float = 40.0 # Tope de carga/perfusion farmaco X (en su unidad de slider)
    max_tasa_remi_ug_kg_min: float = 0.80 # Tope de carga/perfusion farmaco Y (en su unidad de slider)
    flujo_max_ml_h_prop: float = 1200.0  # Limite fisico de bomba farmaco X (mL/h)
    flujo_max_ml_h_remi: float = 1200.0  # Limite fisico de bomba farmaco Y (mL/h)
    # Fase 2 opcional: segundo objetivo clinico en el tiempo (causal desde t_fase2_min)
    fase2_activa: bool = False
    t_fase2_min: float = 15.0
    t_llegada_f2_min: Optional[float] = None
    sup_fase2_nombre: str = 'Probabilidad de Tolerar el Estimulo Electrico (Kern 2004)'
    p_target_fase2: float = 0.80
    pct_opioide_fase2: float = 55.0
    # Pareja IV activa (por defecto Propofol + Remifentanilo)
    farmaco_x: str = 'Propofol'
    farmaco_y: str = 'Remifentanilo'
    modo_itci: str = 'efecto'  # 'efecto' | 'concentracion'
    ce_x_obj_manual: Optional[float] = None
    ce_y_obj_manual: Optional[float] = None
    ce_x_obj2_manual: Optional[float] = None
    ce_y_obj2_manual: Optional[float] = None
    relevo_dinamico: bool = False       # Compensacion dinamica iTCI Fase 1 (sin bolos)
    relevo_dinamico_f2: bool = False    # Compensacion dinamica iTCI Fase 2 (mantenimiento)
    transicion_isobola_f2: bool = False # Transicion guiada sobre la isobola en Fase 2


@dataclass
class ResultadoPlan:
    ce_prop_obj: float
    ce_remi_obj: float
    pct_opioide_usado: float
    puntos_sugeridos: Dict[str, Tuple[float, float, float]]  # nombre -> (pct_y, cx, cy)
    inf_prop_clin: List[Tuple[float, float, float]]  # (t0, t1, en unidad_prop) sobre 0..1440 min
    inf_remi_clin: List[Tuple[float, float, float]]  # (t0, t1, en unidad_remi) sobre 0..1440 min
    unidad_prop: str
    unidad_remi: str
    t: np.ndarray
    cp_prop: np.ndarray
    ce_prop: np.ndarray
    cp_remi: np.ndarray
    ce_remi: np.ndarray
    prob_efecto: np.ndarray
    x_prop: np.ndarray
    x_remi: np.ndarray
    pk_prop: ModeloPK
    pk_remi: ModeloPK
    # Metadatos de Fase 2 (si esta activa)
    fase2_activa: bool = False
    t_fase2_min: float = 0.0
    sup_fase2_nombre: str = ''
    p_target_fase2: float = 0.0
    pct_opioide_fase2: float = 0.0
    ce_prop_obj2: Optional[float] = None
    ce_remi_obj2: Optional[float] = None
    t_pausa_p_f2: float = 0.0
    t_pausa_r_f2: float = 0.0
    # Identidad de la pareja IV
    farmaco_x: str = 'Propofol'
    farmaco_y: str = 'Remifentanilo'
    modo_itci: str = 'efecto'
    p_efectivo_f1: float = 95.0
    p_efectivo_f2: Optional[float] = None
    relevo_meta_prop: Optional[List[Tuple[float, float, float]]] = None
    relevo_meta_remi: Optional[List[Tuple[float, float, float]]] = None


def obtener_isobola_factible(
    paciente: Paciente,
    superficie: SuperficieGreco,
    cfg: ConfigPlan,
    pk_prop_custom: Optional[ModeloPK] = None,
    pk_remi_custom: Optional[ModeloPK] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[float, float, float]]]:
    """Calcula el tramo factible seguro de la isobola y los 3 puntos sugeridos para cualquier pareja IV+IV."""
    fx = getattr(cfg, 'farmaco_x', 'Propofol')
    fy = getattr(cfg, 'farmaco_y', 'Remifentanilo')
    mx = META_IV_OBJ[fx]
    my = META_IV_OBJ[fy]

    pk_p = pk_prop_custom if pk_prop_custom is not None else _crear_pk_fallback_iv(fx, paciente)
    pk_r = pk_remi_custom if pk_remi_custom is not None else _crear_pk_fallback_iv(fy, paciente)
    superficie.edad_ref = float(paciente.edad)

    # Techo seguro de mantenimiento en la isobola (independiente del tope de carga inicial)
    tasa_mant_p_segura = min(cfg.max_tasa_prop_mg_kg_h, float(mx['tasa_mant_cap']))
    tasa_mant_r_segura = min(cfg.max_tasa_remi_ug_kg_min, float(my['tasa_mant_cap']))
    max_t_p = _tasa_max_interna_iv(fx, tasa_mant_p_segura, paciente.peso)
    max_t_r = _tasa_max_interna_iv(fy, tasa_mant_r_segura, paciente.peso)

    if getattr(pk_p, 'es_gas', False):
        ce_p_techo = min(float(mx['ce_max_iso']), max(1.0, float(cfg.max_tasa_prop_mg_kg_h)))
    else:
        ce_p_techo = min(float(mx['ce_max_iso']), max_t_p / ((pk_p.k10 + 0.45 * pk_p.k12 + 0.45 * pk_p.k13) * pk_p.v1))
    if getattr(pk_r, 'es_gas', False):
        ce_r_techo = min(float(my['ce_max_iso']), max(1.0, float(cfg.max_tasa_remi_ug_kg_min)))
    else:
        ce_r_techo = min(float(my['ce_max_iso']), max_t_r / ((pk_r.k10 + (0.12 if fy == 'Fentanilo' else 0.25) * (pk_r.k12 + pk_r.k13)) * pk_r.v1))

    y_min_g = float(my['ce_min_grid'])
    cr_grid = np.linspace(y_min_g, max(y_min_g * 2.0, ce_r_techo), 61)
    cp_grid = superficie.cp_en_isobola(cr_grid, cfg.p_target)
    valid = (~np.isnan(cp_grid)) & (cp_grid >= superficie.cp_min_seguro) & (cp_grid <= ce_p_techo)
    if np.sum(valid) < 2:
        # Relajar piso seguro o ampliar techo ligeramente si el modelo requiere Ce cercana al limite
        valid = (~np.isnan(cp_grid)) & (cp_grid >= 0.1 * superficie.cp_min_seguro) & (cp_grid <= ce_p_techo * 1.35)
    cr_f = cr_grid[valid]
    cp_f = cp_grid[valid]

    if len(cr_f) < 2:
        raise ValueError(
            f"Meta fuera de rango factible sobre la isobola ({fx} + {fy}) con los limites actuales. "
            f"Ajusta la Meta o el tope de carga."
        )

    def punto_en_pct(pct: float) -> Tuple[float, float]:
        idx_f = (np.clip(pct, 0.0, 100.0) / 100.0) * (len(cr_f) - 1)
        i0 = int(np.floor(idx_f))
        i1 = min(len(cr_f) - 1, i0 + 1)
        w = idx_f - i0
        return float(cp_f[i0] * (1 - w) + cp_f[i1] * w), float(cr_f[i0] * (1 - w) + cr_f[i1] * w)

    sugeridos = {
        'Conservador': (20.0, *punto_en_pct(20.0)),
        'Equilibrado': (55.0, *punto_en_pct(55.0)),
        'Despertar Optimo': (95.0, *punto_en_pct(95.0)),
    }
    return cp_f, cr_f, sugeridos



def _cortes_optimos_bet(pk: ModeloPK, t_ini: float, t_fin: float, n_tramos: int, min_dur: float = 3.0) -> List[float]:
    """Segmentacion optima global (Bellman 1D) de I_BET(t) con duracion minima clinica (>=3 min) y parsimonia."""
    if n_tramos <= 1 or t_fin <= t_ini + min_dur + 0.5:
        return []
    cands = [float(t_ini)]
    t_start_int = int(np.ceil(t_ini + min_dur - 1e-9))
    for m in range(t_start_int, int(t_fin)):
        if m <= 20:
            if m % 2 == 0 or m % 3 == 0:
                cands.append(float(m))
        elif m <= 60:
            if m % 5 == 0:
                cands.append(float(m))
        elif m <= 360:
            if m % 15 == 0:
                cands.append(float(m))
        else:
            if m % 60 == 0:
                cands.append(float(m))
    cands.append(float(t_fin))
    cands = sorted(set(cands))
    M = len(cands)
    if M <= 2:
        return []
    K = min(int(n_tramos), M - 1)

    t_a = np.arange(t_ini, min(t_fin, 360.0) + 1e-9, 0.5)
    if t_fin > 360.0:
        t_b = np.arange(max(t_ini, 360.0) + 2.0, t_fin + 1e-9, 2.0)
        t_f = np.concatenate([t_a, t_b])
    else:
        t_f = t_a
    if t_f[-1] < t_fin - 1e-6:
        t_f = np.append(t_f, float(t_fin))
    dt_f = np.diff(t_f, prepend=t_f[0])
    dt_f[0] = dt_f[1] if len(dt_f) > 1 else 0.5

    y = pk.k10 + pk.k12 * np.exp(-pk.k21 * t_f) + pk.k13 * np.exp(-pk.k31 * t_f)
    if (np.max(y) - np.min(y)) <= 1e-6 * max(1e-6, float(np.max(y))):
        return []

    w = dt_f
    S0 = np.concatenate([[0.0], np.cumsum(w)])
    S1 = np.concatenate([[0.0], np.cumsum(w * y)])
    S2 = np.concatenate([[0.0], np.cumsum(w * y * y)])

    idx_map = [int(np.argmin(np.abs(t_f - c))) for c in cands]
    cost = np.full((M, M), np.inf)
    for i in range(M):
        ai = idx_map[i]
        for j in range(i + 1, M):
            if (cands[j] - cands[i]) < min_dur - 1e-6 and j < M - 1:
                continue
            bj = idx_map[j]
            if bj <= ai:
                continue
            W = S0[bj + 1] - S0[ai]
            if W <= 1e-12:
                continue
            s1 = S1[bj + 1] - S1[ai]
            s2 = S2[bj + 1] - S2[ai]
            cost[i, j] = max(0.0, s2 - (s1 * s1) / W)

    dp = np.full((K + 1, M), np.inf)
    prev = np.full((K + 1, M), -1, dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, K + 1):
        for j in range(k, M):
            vals = dp[k - 1, :j] + cost[:j, j]
            bi = int(np.argmin(vals))
            dp[k, j] = vals[bi]
            prev[k, j] = bi

    # Parsimonia: detenerse cuando el error BET normalizado <= 0.8% o la mejora marginal < 0.20%
    W_tot = max(1e-9, float(S0[idx_map[-1]] - S0[idx_map[0]]))
    y_ref = max(1e-6, float(pk.k10))
    k_opt = 1
    prev_err = np.inf
    for k in range(1, K + 1):
        if not np.isfinite(dp[k, M - 1]):
            continue
        err_k = float(np.sqrt(max(0.0, dp[k, M - 1]) / W_tot)) / y_ref * 100.0
        k_opt = k
        if err_k <= 0.8 or (k >= 2 and (prev_err - err_k) < 0.20):
            break
        prev_err = err_k

    cuts = []
    cur = M - 1
    for k in range(k_opt, 0, -1):
        cur = prev[k, cur]
        if cur > 0:
            cuts.append(cands[cur])
    return sorted(cuts)


def _simular_ce_sec_desde_cp(cp_arr: np.ndarray, ke0_sec: float, dt: float, ce_ini: float = 0.0) -> np.ndarray:
    """Integra exactamente un segundo compartimento efector (MEPD) desde Cp(t)."""
    out = np.zeros(len(cp_arr), dtype=float)
    dec = float(np.exp(-max(1e-6, float(ke0_sec)) * dt))
    c_s = float(ce_ini)
    for i in range(len(cp_arr)):
        c_s = c_s * dec + float(cp_arr[i]) * (1.0 - dec)
        out[i] = c_s
    return out


def _disenar_infusiones_causales(
    pk: ModeloPK,
    ce_obj: float,
    t_llegada_min: float,
    max_pasos: int,
    sobretiro_cp_pct: float,
    max_tasa_abs_min: float,
    factor_tasa_clinica: float,
    paso_tasa_clinica: float,
    t_max_global: float = T_MAX_SIM_MIN,
    dt: float = 0.1,
    cp_max_abs: Optional[float] = None,
    ke0_sec: Optional[float] = None,
    ce_sec_max: Optional[float] = None,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """
    Calculo 100% CAUSAL paso a paso desde t=0 hasta t_max_global (solo infusiones cuantizadas
    y pausas de equilibracion, sin bolos):
    - En modo Sitio del Efecto (Ce): busca automaticamente el par optimo (Carga [0, t_carga] +
      Pausa de equilibracion [t_carga, t_llegada]) para que Cp y Ce se crucen en equilibrio
      justo en t_llegada respetando Tope max carga, Flujo max, Sobretiro Cp y Freno Ce <= +5%,
      y luego mantiene Ce estable en meseta desde t_llegada en adelante.
    - En modo Plasma (Cp) o cuando max_pasos < 3: usa carga continua directa sin pausa.
    """
    techo_cp = ce_obj * (1.0 + max(0.0, sobretiro_cp_pct) / 100.0)
    if cp_max_abs is not None and float(cp_max_abs) > 0.0:
        techo_cp = min(techo_cp, float(cp_max_abs))
    usa_mepd = (ke0_sec is not None and float(ke0_sec) > 1e-6 and ce_sec_max is not None and float(ce_sec_max) > 0.0)
    ke0_s_val = float(ke0_sec) if usa_mepd else 0.0
    techo_ce_sec = float(ce_sec_max) if usa_mepd else 1e12
    techo_ce = ce_obj * 1.05
    Phi, Gamma = pk.discretizar(dt)

    t_c1 = float(max(1.5, round(t_llegada_min * 2.0) / 2.0))
    n_c1 = max(1, int(round(t_c1 / dt)))
    max_tasa_clin = max_tasa_abs_min * factor_tasa_clinica
    es_sitio_efecto = (pk.ke0 < 10.0)

    # Precomputo de inercia post-llegada (u=0) para garantizar freno estricto Ce <= +5%
    t_inercia = float(np.clip(2.0 / max(1e-3, pk.ke0), 2.0, 12.0)) if es_sitio_efecto else 0.5
    n_iner = max(1, int(round(t_inercia / dt)))
    phi_pows = np.zeros((n_iner, 4, 4), dtype=float)
    P_curr = Phi.copy()
    for j in range(n_iner):
        phi_pows[j] = P_curr
        P_curr = Phi @ P_curr
    phi_row3 = phi_pows[:, 3, :]  # (n_iner, 4)

    # --- Fase 1: Carga controlada (+ Pausa de equilibracion opcional en Ce) ---
    allow_pause = (es_sitio_efecto and max_pasos >= 3 and t_c1 >= 2.0)
    if allow_pause:
        # Pausa de equilibracion minima de 0.5 min (30 s) para no solapar la alerta dinamica de 10 s
        t_cargas = [round(k * 0.5, 1) for k in range(2, int(round(t_c1 * 2)) + 1)]
    else:
        t_cargas = [t_c1]

    best = None  # (score, tc, r_abs, r_clin, x_end)
    for tc in t_cargas:
        n_on = max(1, int(round(tc / dt)))
        x_u = np.zeros(4, dtype=float)
        cp_u = np.zeros(n_c1, dtype=float)
        ce_u = np.zeros(n_c1, dtype=float)
        for i in range(n_c1):
            x_u = Phi @ x_u + (Gamma if i < n_on else 0.0)
            cp_u[i] = x_u[0] / pk.v1
            ce_u[i] = x_u[3]
        ce_u_end = float(ce_u[-1])
        cp_u_end = float(cp_u[-1])
        if ce_u_end <= 1e-12:
            continue

        r_lim = max_tasa_abs_min
        cp_u_max = float(np.max(cp_u))
        if cp_u_max > 1e-12:
            r_lim = min(r_lim, (techo_cp * 1.02) / cp_u_max)
        ce_u_max = float(np.max(ce_u))
        if es_sitio_efecto and ce_u_max > 1e-12:
            r_lim = min(r_lim, techo_ce / ce_u_max)
        ce_coast_u_max = float(np.max(phi_row3 @ x_u)) if es_sitio_efecto else 0.0
        if es_sitio_efecto and ce_coast_u_max > 1e-12:
            r_lim = min(r_lim, techo_ce / ce_coast_u_max)
        ce_sec_u_max = 0.0
        if usa_mepd:
            ce_sec_u = _simular_ce_sec_desde_cp(cp_u, ke0_s_val, dt, 0.0)
            cp_coast_u = (phi_pows[:, 0, :] @ x_u) / pk.v1
            ce_sec_coast_u = _simular_ce_sec_desde_cp(cp_coast_u, ke0_s_val, dt, float(ce_sec_u[-1]))
            ce_sec_u_max = max(float(np.max(ce_sec_u)), float(np.max(ce_sec_coast_u)))
            if ce_sec_u_max > 1e-12:
                r_lim = min(r_lim, (techo_ce_sec * 1.01) / ce_sec_u_max)

        r_des = min(r_lim, ce_obj / ce_u_end)
        r_clin = float(np.clip(redondear_paso(r_des * factor_tasa_clinica, paso_tasa_clinica), 0.0, max_tasa_clin))
        r_abs = r_clin / factor_tasa_clinica
        while r_clin > paso_tasa_clinica and (
            r_abs * cp_u_max > techo_cp * 1.02
            or (es_sitio_efecto and r_abs * ce_u_max > techo_ce)
            or (es_sitio_efecto and r_abs * ce_coast_u_max > techo_ce)
            or (usa_mepd and r_abs * ce_sec_u_max > techo_ce_sec * 1.01)
        ):
            r_clin = round(r_clin - paso_tasa_clinica, 6)
            r_abs = r_clin / factor_tasa_clinica

        ce_end = r_abs * ce_u_end
        cp_end = r_abs * cp_u_end
        err_ce = abs(ce_end - ce_obj) / max(ce_obj, 1e-6)
        shortfall = max(0.0, ce_obj - ce_end) / max(ce_obj, 1e-6)
        dip_pen = max(0.0, 0.92 * ce_obj - cp_end) / max(ce_obj, 1e-6) if es_sitio_efecto else 0.0
        eq_pen = abs(cp_end - ce_obj) / max(ce_obj, 1e-6) if es_sitio_efecto else 0.0
        pause_pen = 0.01 if tc < t_c1 - 1e-6 else 0.0
        score = 5.0 * shortfall + 2.0 * err_ce + 3.0 * dip_pen + 0.35 * eq_pen + pause_pen
        if best is None or score < best[0]:
            best = (score, tc, r_abs, r_clin, r_abs * x_u)

    if best is None:
        return [(0.0, t_max_global, 0.0)], [(0.0, t_max_global, 0.0)]

    _, tc_best, r_abs_1, r_clin_1, x_actual = best
    perfs_abs: List[Tuple[float, float, float]] = [(0.0, tc_best, r_abs_1)]
    perfs_clin: List[Tuple[float, float, float]] = [(0.0, tc_best, r_clin_1)]
    if tc_best < t_c1 - 1e-6:
        perfs_abs.append((tc_best, t_c1, 0.0))
        perfs_clin.append((tc_best, t_c1, 0.0))

    # Meseta protectora de 2 tramos (MEPD / tope directo Cp, Fig. 7D):
    # Cuando el techo estricto de Cp o 2° efecto frena un escalon unico y no llega a Ce*,
    # sube rapido al techo en [0, t_pico] y sostiene la meseta en [t_pico, t_c1] sin violar techos.
    if (usa_mepd or (cp_max_abs is not None and float(cp_max_abs) > 0.0)) and es_sitio_efecto and max_pasos >= 4 and t_c1 >= 2.0:
        ce_best_1 = float(x_actual[3])
        if ce_best_1 < 0.96 * ce_obj:
            best_2s = None  # (score, t_p, r1a, r1c, r2a, r2c, x_end)
            tp_cands = [round(k * 0.5, 1) for k in range(1, min(int(round(t_c1 * 2)), 6))]
            for t_p in tp_cands:
                if t_p >= t_c1 - 0.5 + 1e-6:
                    continue
                n1 = max(1, int(round(t_p / dt)))
                n2 = max(1, int(round((t_c1 - t_p) / dt)))
                xu1 = np.zeros(4, dtype=float)
                cp_u1 = np.zeros(n1, dtype=float)
                for _i in range(n1):
                    xu1 = Phi @ xu1 + Gamma
                    cp_u1[_i] = xu1[0] / pk.v1
                r1_lim = max_tasa_abs_min
                if float(np.max(cp_u1)) > 1e-12:
                    r1_lim = min(r1_lim, (techo_cp * 1.01) / float(np.max(cp_u1)))
                if usa_mepd:
                    cs_u1 = _simular_ce_sec_desde_cp(cp_u1, ke0_s_val, dt, 0.0)
                    if float(np.max(cs_u1)) > 1e-12:
                        r1_lim = min(r1_lim, (techo_ce_sec * 1.01) / float(np.max(cs_u1)))
                r1_c = float(np.clip(redondear_paso(r1_lim * factor_tasa_clinica, paso_tasa_clinica), 0.0, max_tasa_clin))
                r1_a = r1_c / factor_tasa_clinica
                while r1_c > paso_tasa_clinica and r1_a * float(np.max(cp_u1)) > techo_cp * 1.01:
                    r1_c = round(r1_c - paso_tasa_clinica, 6)
                    r1_a = r1_c / factor_tasa_clinica
                x1 = r1_a * xu1
                cs1_end = float(_simular_ce_sec_desde_cp(r1_a * cp_u1, ke0_s_val, dt, 0.0)[-1]) if usa_mepd else 0.0
                xf2 = x1.copy()
                xu2 = np.zeros(4, dtype=float)
                cp_f2 = np.zeros(n2, dtype=float)
                cp_u2 = np.zeros(n2, dtype=float)
                ce_f2 = np.zeros(n2, dtype=float)
                ce_u2 = np.zeros(n2, dtype=float)
                for _i in range(n2):
                    xf2 = Phi @ xf2
                    xu2 = Phi @ xu2 + Gamma
                    cp_f2[_i] = xf2[0] / pk.v1
                    cp_u2[_i] = xu2[0] / pk.v1
                    ce_f2[_i] = xf2[3]
                    ce_u2[_i] = xu2[3]
                r2_lim = max_tasa_abs_min
                m_cp2 = cp_u2 > 1e-12
                if np.any(m_cp2):
                    r2_lim = min(r2_lim, float(np.min((techo_cp * 1.01 - cp_f2[m_cp2]) / cp_u2[m_cp2])))
                if usa_mepd:
                    cs_f2 = _simular_ce_sec_desde_cp(cp_f2, ke0_s_val, dt, cs1_end)
                    cs_u2 = _simular_ce_sec_desde_cp(cp_u2, ke0_s_val, dt, 0.0)
                    m_cs2 = cs_u2 > 1e-12
                    if np.any(m_cs2):
                        r2_lim = min(r2_lim, float(np.min((techo_ce_sec * 1.01 - cs_f2[m_cs2]) / cs_u2[m_cs2])))
                r2_lim = max(0.0, r2_lim)
                r2_des = min(r2_lim, max(0.0, (ce_obj - float(ce_f2[-1])) / max(1e-12, float(ce_u2[-1]))))
                r2_c = float(np.clip(redondear_paso(r2_des * factor_tasa_clinica, paso_tasa_clinica), 0.0, max_tasa_clin))
                r2_a = r2_c / factor_tasa_clinica
                while r2_c > paso_tasa_clinica:
                    cp_t2 = cp_f2 + r2_a * cp_u2
                    ce_t2 = ce_f2 + r2_a * ce_u2
                    x_e2 = xf2 + r2_a * xu2
                    bad = (float(np.max(cp_t2)) > techo_cp * 1.02) or (float(np.max(ce_t2)) > techo_ce) or (float(np.max(phi_row3 @ x_e2)) > techo_ce)
                    if (not bad) and usa_mepd:
                        cs_t2 = cs_f2 + r2_a * cs_u2
                        bad = float(np.max(cs_t2)) > techo_ce_sec * 1.02
                    if not bad:
                        break
                    r2_c = round(r2_c - paso_tasa_clinica, 6)
                    r2_a = r2_c / factor_tasa_clinica
                x_e2 = xf2 + r2_a * xu2
                ce_e2 = float(x_e2[3])
                err2 = abs(ce_e2 - ce_obj) / max(ce_obj, 1e-6)
                sh2 = max(0.0, ce_obj - ce_e2) / max(ce_obj, 1e-6)
                sc2 = 5.0 * sh2 + 2.0 * err2
                if best_2s is None or sc2 < best_2s[0]:
                    best_2s = (sc2, t_p, r1_a, r1_c, r2_a, r2_c, x_e2)
            if best_2s is not None and float(best_2s[6][3]) > ce_best_1 + 0.02 * ce_obj:
                _, t_p, r1_a, r1_c, r2_a, r2_c, x_actual = best_2s
                perfs_abs = [(0.0, t_p, r1_a), (t_p, t_c1, r2_a)]
                perfs_clin = [(0.0, t_p, r1_c), (t_p, t_c1, r2_c)]

    # --- Fase 2: Escalera de mantenimiento optima global (Bellman 1D sobre I_BET) ---
    max_mant = max(1, max_pasos - len(perfs_abs))
    cortes_opt = _cortes_optimos_bet(pk, t_c1, t_max_global, max_mant)
    cortes: List[float] = [t_c1] + [float(c) for c in cortes_opt if t_c1 + 2.0 <= c <= t_max_global - 5.0]
    cortes = cortes[:max_mant]
    puntos = cortes + [t_max_global]
    bloques = [(puntos[i], puntos[i + 1]) for i in range(len(puntos) - 1)]

    for (a, b) in bloques:
        n_steps = max(1, int(round((b - a) / dt)))
        x_free = x_actual.copy()
        x_unit = np.zeros(4, dtype=float)
        ce_free = np.zeros(n_steps, dtype=float)
        ce_unit = np.zeros(n_steps, dtype=float)
        cp_free = np.zeros(n_steps, dtype=float)
        cp_unit = np.zeros(n_steps, dtype=float)

        for i in range(n_steps):
            x_free = Phi @ x_free
            x_unit = Phi @ x_unit + Gamma * 1.0
            cp_free[i] = x_free[0] / pk.v1
            ce_free[i] = x_free[3]
            cp_unit[i] = x_unit[0] / pk.v1
            ce_unit[i] = x_unit[3]

        num = float(np.dot(ce_unit, ce_obj - ce_free))
        den = float(np.dot(ce_unit, ce_unit)) + 1e-12
        r_abs = float(np.clip(num / den, 0.0, max_tasa_abs_min))

        r_clin = redondear_paso(r_abs * factor_tasa_clinica, paso_tasa_clinica)
        r_clin = float(np.clip(r_clin, 0.0, max_tasa_clin))
        r_abs = r_clin / factor_tasa_clinica

        ce_sec_ini_b = 0.0
        if usa_mepd:
            # Estimar ce_sec al inicio del bloque (conservador: max entre Cp actual y Ce actual)
            ce_sec_ini_b = min(techo_ce_sec, float(x_actual[0] / pk.v1))
            cs_f_m = _simular_ce_sec_desde_cp(cp_free, ke0_s_val, dt, ce_sec_ini_b)
            cs_u_m = _simular_ce_sec_desde_cp(cp_unit, ke0_s_val, dt, 0.0)
        while r_clin > paso_tasa_clinica:
            excede_cp = float(np.max(cp_free + r_abs * cp_unit)) > techo_cp * 1.02
            excede_cs = usa_mepd and (float(np.max(cs_f_m + r_abs * cs_u_m)) > techo_ce_sec * 1.02)
            if not (excede_cp or excede_cs):
                break
            r_clin = round(r_clin - paso_tasa_clinica, 6)
            r_abs = r_clin / factor_tasa_clinica

        x_actual = x_free + r_abs * x_unit
        perfs_abs.append((a, b, r_abs))
        perfs_clin.append((a, b, r_clin))

    # Fusionar escalones consecutivos con la misma velocidad clinica
    merged_abs: List[Tuple[float, float, float]] = []
    merged_clin: List[Tuple[float, float, float]] = []
    for (a, b, ra), (_, _, rc) in zip(perfs_abs, perfs_clin):
        if merged_clin and abs(merged_clin[-1][2] - rc) < 1e-9:
            merged_abs[-1] = (merged_abs[-1][0], b, ra)
            merged_clin[-1] = (merged_clin[-1][0], b, rc)
        else:
            merged_abs.append((a, b, ra))
            merged_clin.append((a, b, rc))

    return merged_abs, merged_clin


def _excede_techo_cp_sin_castigar_heredado(
    cp_tot: np.ndarray,
    cp_ini: float,
    techo_cp_tol: float
) -> bool:
    """
    Vigila el techo de sobretiro Cp sin castigar la tasa de todo el bloque
    cuando Cp ya entra por encima del techo heredado del escalon anterior.
    Solo frena si la nueva tasa genera un nuevo rebote por encima del techo
    tras el transitorio de caida inicial (o mantiene el final por encima).
    """
    if cp_ini <= techo_cp_tol:
        return bool(float(np.max(cp_tot)) > techo_cp_tol)
    bajo_mask = cp_tot <= techo_cp_tol
    if np.any(bajo_mask):
        i_start = int(np.argmax(bajo_mask))
        return bool(float(np.max(cp_tot[i_start:])) > techo_cp_tol)
    return bool(float(cp_tot[-1]) > techo_cp_tol)


def _disenar_infusiones_relevo_causal(
    pk: ModeloPK,
    ce_obj_fn,
    ce_ss: float,
    t_llegada_min: float,
    max_pasos: int,
    sobretiro_cp_pct: float,
    max_tasa_abs_min: float,
    factor_tasa_clinica: float,
    paso_tasa_clinica: float,
    t_max_global: float = T_MAX_SIM_MIN,
    dt: float = 0.1,
    out_meta: Optional[List[Tuple[float, float, float]]] = None
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """
    Optimizacion co-agente (iTCI) 100% CAUSAL y SIN BOLOS:
    Cada escalon plano del farmaco rapido apunta a la Ce requerida por la isosuperficie
    dada la concentracion REAL del farmaco lento en ese tramo. Cuando baja tras la
    compensacion inicial, inserta una pausa anticipada corta para aterrizar suavemente
    en Ce objetivo sin sobrecaida ni rebote.
    """
    Phi, Gamma = pk.discretizar(dt)
    t_c1 = float(max(2.0, round(t_llegada_min * 2.0) / 2.0))
    t_c2 = float(max(t_c1 + 3.0, min(9.0, t_c1 + 5.0)))
    cortes_candidatos = [t_c1, t_c2, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]
    cortes: List[float] = []
    for c in cortes_candidatos:
        if c < t_c1 - 1e-6 or c >= t_max_global - 10.0:
            continue
        if not cortes or c >= cortes[-1] + 2.5:
            cortes.append(float(c))
    cortes = cortes[:max(0, max(max_pasos, 6) - 1)]

    puntos = [0.0] + cortes + [t_max_global]
    bloques = [(puntos[i], puntos[i + 1]) for i in range(len(puntos) - 1)]

    max_tasa_clin = max_tasa_abs_min * factor_tasa_clinica
    x_actual = np.zeros(4, dtype=float)
    perfs_abs: List[Tuple[float, float, float]] = []
    perfs_clin: List[Tuple[float, float, float]] = []
    if out_meta is not None:
        out_meta.clear()

    for idx_b, (a, b) in enumerate(bloques):
        ce_b = float(ce_obj_fn(a, b, idx_b))
        if not np.isfinite(ce_b) or ce_b <= 0.0:
            ce_b = float(ce_ss)
        if out_meta is not None:
            out_meta.append((float(a), float(b), float(ce_b)))
        techo_cp = ce_b * (1.0 + max(0.0, sobretiro_cp_pct) / 100.0)
        techo_ce = ce_b * 1.06

        a_eff = float(a)
        hubo_pausa_desc = False
        if idx_b > 0:
            ce_ini = float(x_actual[3])
            tol_desc = max(0.03, 0.02 * max(ce_b, 1.0))
            if ce_ini > ce_b + tol_desc:
                pasos_p, x_tras_p = pk.calcular_pausa_tci_anticipada(
                    x_ini=x_actual, ce_obj_bajo=ce_b,
                    factor_clin=factor_tasa_clinica, paso_clin=paso_tasa_clinica,
                    max_pausa_min=min(b - a, 12.0), dt=dt
                )
                t_pausa = round(pasos_p * dt, 1)
                if t_pausa >= 0.2 and (a + t_pausa) < (b - 0.5):
                    a_pausa_fin = round(a + t_pausa, 1)
                    perfs_abs.append((a, a_pausa_fin, 0.0))
                    perfs_clin.append((a, a_pausa_fin, 0.0))
                    x_actual = x_tras_p.copy()
                    a_eff = a_pausa_fin
                    hubo_pausa_desc = True

        n_steps = max(1, int(round((b - a_eff) / dt)))
        cp_ini_b = float(x_actual[0] / pk.v1)
        x_free = x_actual.copy()
        x_unit = np.zeros(4, dtype=float)
        ce_free = np.zeros(n_steps, dtype=float)
        ce_unit = np.zeros(n_steps, dtype=float)
        cp_free = np.zeros(n_steps, dtype=float)
        cp_unit = np.zeros(n_steps, dtype=float)

        for i in range(n_steps):
            x_free = Phi @ x_free
            x_unit = Phi @ x_unit + Gamma * 1.0
            cp_free[i] = x_free[0] / pk.v1
            ce_free[i] = x_free[3]
            cp_unit[i] = x_unit[0] / pk.v1
            ce_unit[i] = x_unit[3]

        # En el bloque de carga (idx_b == 0) apuntamos al final del tramo (t = t_llegada)
        if idx_b == 0:
            i_ini = max(0, int(round(n_steps * 0.80)))
        elif hubo_pausa_desc:
            i_ini = 0
        else:
            i_ini = max(0, int(round(n_steps * 0.25)))
        num = float(np.dot(ce_unit[i_ini:], ce_b - ce_free[i_ini:]))
        den = float(np.dot(ce_unit[i_ini:], ce_unit[i_ini:])) + 1e-12
        r_abs = float(np.clip(num / den, 0.0, max_tasa_abs_min))

        r_clin = redondear_paso(r_abs * factor_tasa_clinica, paso_tasa_clinica)
        r_clin = float(np.clip(r_clin, 0.0, max_tasa_clin))
        r_abs = r_clin / factor_tasa_clinica

        while r_clin > paso_tasa_clinica:
            excede_cp = _excede_techo_cp_sin_castigar_heredado(
                cp_free + r_abs * cp_unit, cp_ini_b, techo_cp * 1.02
            )
            excede_ce = (idx_b == 0) and (float(np.max(ce_free + r_abs * ce_unit)) > techo_ce)
            if not (excede_cp or excede_ce):
                break
            r_clin = round(r_clin - paso_tasa_clinica, 6)
            r_abs = r_clin / factor_tasa_clinica

        x_actual = x_free + r_abs * x_unit
        if perfs_clin and perfs_clin[-1][2] > 1e-9 and abs(perfs_clin[-1][2] - r_clin) < 1e-9:
            perfs_abs[-1] = (perfs_abs[-1][0], b, r_abs)
            perfs_clin[-1] = (perfs_clin[-1][0], b, r_clin)
        else:
            perfs_abs.append((a_eff, b, r_abs))
            perfs_clin.append((a_eff, b, r_clin))

    return perfs_abs, perfs_clin


def _disenar_infusiones_fase2_causales(
    pk: ModeloPK,
    x_ini: np.ndarray,
    t_inicio: float,
    ce_obj2: float,
    t_llegada_min: float,
    max_pasos: int,
    sobretiro_cp_pct: float,
    max_tasa_abs_min: float,
    factor_tasa_clinica: float,
    paso_tasa_clinica: float,
    t_max_global: float = T_MAX_SIM_MIN,
    dt: float = 0.1,
    ce_obj2_fn=None,
    cp_max_abs: Optional[float] = None,
    ke0_sec: Optional[float] = None,
    ce_sec_max: Optional[float] = None,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], float]:
    """
    Continua el plan 100% CAUSAL desde t_inicio partiendo del estado real x_ini:
    - Si Ce actual > ce_obj2: inserta pausa automatica (tasa 0) hasta cruzar ce_obj2 y luego mantiene.
    - Si Ce actual < ce_obj2: aplica escalon de ascenso respetando el techo de sobretiro Cp y mantiene.
    """
    Phi, Gamma = pk.discretizar(dt)
    x_actual = x_ini.copy()
    perfs_abs: List[Tuple[float, float, float]] = []
    perfs_clin: List[Tuple[float, float, float]] = []
    t_pausa = 0.0
    t_arranque = float(t_inicio)

    ce_obj2_ini = float(ce_obj2)
    if ce_obj2_fn is not None:
        _c0 = float(ce_obj2_fn(t_inicio, min(t_inicio + 15.0, t_max_global), 0))
        if np.isfinite(_c0) and _c0 > 0.0:
            ce_obj2_ini = _c0

    ce_ini = float(x_actual[3])
    tol_cambio = max(0.03, 0.02 * max(ce_obj2_ini, 1.0))
    es_descenso = ce_ini > ce_obj2_ini + tol_cambio
    es_ascenso = ce_ini < ce_obj2_ini - tol_cambio

    desc_acelerado = False
    if es_descenso:
        pasos_p_anti, _ = pk.calcular_pausa_tci_anticipada(
            x_ini=x_actual, ce_obj_bajo=ce_obj2_ini,
            factor_clin=factor_tasa_clinica, paso_clin=paso_tasa_clinica,
            max_pausa_min=min(45.0, t_max_global - t_inicio), dt=dt
        )
        pasos_p, x_actual = pk.calcular_pausa_tci_anticipada(
            x_ini=x_actual, ce_obj_bajo=ce_obj2_ini,
            factor_clin=factor_tasa_clinica, paso_clin=paso_tasa_clinica,
            max_pausa_min=min(45.0, t_max_global - t_inicio), dt=dt,
            t_llegada_deseado=t_llegada_min
        )
        desc_acelerado = pasos_p > pasos_p_anti
        t_pausa = round(pasos_p * dt, 1)
        t_arranque = min(t_max_global, round(t_inicio + t_pausa, 1))
        if t_arranque > t_inicio + 1e-6:
            perfs_abs.append((t_inicio, t_arranque, 0.0))
            perfs_clin.append((t_inicio, t_arranque, 0.0))

    if t_arranque >= t_max_global - 1.0:
        return perfs_abs, perfs_clin, t_pausa

    techo_cp = ce_obj2 * (1.0 + max(0.0, sobretiro_cp_pct) / 100.0)
    techo_ce2 = ce_obj2 * 1.05
    r_mant_est2 = ce_obj2 * (pk.k10 + 0.30 * (pk.k12 + pk.k13)) * pk.v1
    if es_ascenso:
        t_c1 = float(max(2.0, round(t_llegada_min * 1.15)))
        offsets = [t_c1, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]
    elif es_descenso and desc_acelerado:
        offsets = [5.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]
    else:
        offsets = [15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 720.0, 1080.0]

    cortes: List[float] = []
    for off in offsets:
        c = round(t_arranque + off, 1)
        if c >= t_max_global - 10.0:
            continue
        if not cortes or c >= cortes[-1] + 3.0:
            cortes.append(float(c))
    cortes = cortes[:max(0, max_pasos - 1)]

    puntos = [t_arranque] + cortes + [t_max_global]
    bloques = [(puntos[i], puntos[i + 1]) for i in range(len(puntos) - 1)]
    max_tasa_clin = max_tasa_abs_min * factor_tasa_clinica

    seg_abs: List[Tuple[float, float, float]] = []
    seg_clin: List[Tuple[float, float, float]] = []
    for idx_b, (a, b) in enumerate(bloques):
        n_steps = max(1, int(round((b - a) / dt)))
        x_free = x_actual.copy()
        x_unit = np.zeros(4, dtype=float)
        ce_free = np.zeros(n_steps, dtype=float)
        ce_unit = np.zeros(n_steps, dtype=float)
        cp_free = np.zeros(n_steps, dtype=float)
        cp_unit = np.zeros(n_steps, dtype=float)

        for i in range(n_steps):
            x_free = Phi @ x_free
            x_unit = Phi @ x_unit + Gamma * 1.0
            cp_free[i] = x_free[0] / pk.v1
            ce_free[i] = x_free[3]
            cp_unit[i] = x_unit[0] / pk.v1
            ce_unit[i] = x_unit[3]

        ce_b2 = float(ce_obj2)
        if ce_obj2_fn is not None:
            _cb = float(ce_obj2_fn(a, b, idx_b))
            if np.isfinite(_cb) and _cb > 0.0:
                ce_b2 = _cb
        techo_cp_b = ce_b2 * (1.0 + max(0.0, sobretiro_cp_pct) / 100.0)
        if cp_max_abs is not None and float(cp_max_abs) > 0.0:
            techo_cp_b = min(techo_cp_b, float(cp_max_abs))
        usa_mepd_f2 = (ke0_sec is not None and float(ke0_sec) > 1e-6 and ce_sec_max is not None and float(ce_sec_max) > 0.0)
        if usa_mepd_f2:
            cs_f2_b = _simular_ce_sec_desde_cp(cp_free, float(ke0_sec), dt, min(float(ce_sec_max), float(x_actual[0] / pk.v1)))
            cs_u2_b = _simular_ce_sec_desde_cp(cp_unit, float(ke0_sec), dt, 0.0)
        techo_ce2_b = ce_b2 * 1.05
        r_mant_est2_b = ce_b2 * (pk.k10 + 0.30 * (pk.k12 + pk.k13)) * pk.v1

        i_ini = max(0, int(round(n_steps * 0.65))) if (es_ascenso and idx_b == 0) else 0
        num = float(np.dot(ce_unit[i_ini:], ce_b2 - ce_free[i_ini:]))
        den = float(np.dot(ce_unit[i_ini:], ce_unit[i_ini:])) + 1e-12
        r_abs = float(np.clip(num / den, 0.0, max_tasa_abs_min))

        r_clin = redondear_paso(r_abs * factor_tasa_clinica, paso_tasa_clinica)
        r_clin = float(np.clip(r_clin, 0.0, max_tasa_clin))
        r_abs = r_clin / factor_tasa_clinica

        if es_ascenso and idx_b == 0:
            t_inercia2 = float(np.clip(2.0 / max(1e-3, pk.ke0), 2.0, 15.0))
            n_inercia = max(1, int(round(t_inercia2 / dt)))
            xp_f = x_free.copy()
            xp_u = x_unit.copy()
            ce_post_free = np.zeros(n_inercia, dtype=float)
            ce_post_unit = np.zeros(n_inercia, dtype=float)
            for _k in range(n_inercia):
                xp_f = Phi @ xp_f + Gamma * r_mant_est2_b
                xp_u = Phi @ xp_u
                ce_post_free[_k] = xp_f[3]
                ce_post_unit[_k] = xp_u[3]

        cp_ini_f2 = float(x_actual[0] / pk.v1)
        while r_clin > paso_tasa_clinica:
            excede_cp = _excede_techo_cp_sin_castigar_heredado(
                cp_free + r_abs * cp_unit, cp_ini_f2, techo_cp_b * 1.02
            )
            if es_ascenso and idx_b == 0:
                pico_ce = max(
                    float(np.max(ce_free + r_abs * ce_unit)),
                    float(np.max(ce_post_free + r_abs * ce_post_unit))
                )
                excede_ce = pico_ce > techo_ce2_b
            else:
                excede_ce = False
            excede_cs2 = usa_mepd_f2 and (float(np.max(cs_f2_b + r_abs * cs_u2_b)) > float(ce_sec_max) * 1.02)
            if not (excede_cp or excede_ce or excede_cs2):
                break
            r_clin = round(r_clin - paso_tasa_clinica, 6)
            r_abs = r_clin / factor_tasa_clinica

        x_actual = x_free + r_abs * x_unit
        seg_abs.append((a, b, r_abs))
        seg_clin.append((a, b, r_clin))

    # Fusionar escalones consecutivos de Fase 2 con la misma tasa redondeada
    for (a, b, ra), (_, _, rc) in zip(seg_abs, seg_clin):
        if perfs_clin and perfs_clin[-1][2] > 1e-9 and abs(perfs_clin[-1][2] - rc) < 1e-9:
            perfs_abs[-1] = (perfs_abs[-1][0], b, ra)
            perfs_clin[-1] = (perfs_clin[-1][0], b, rc)
        else:
            perfs_abs.append((a, b, ra))
            perfs_clin.append((a, b, rc))

    return perfs_abs, perfs_clin, t_pausa



def _disenar_transicion_isobola_f2(
    pk_co: ModeloPK,
    x_ini_co: np.ndarray,
    t_inicio: float,
    ce_obj2_co: float,
    ce_guide_grid: np.ndarray,
    t_grid: np.ndarray,
    sup_f2,
    p_target_f2: float,
    co_es_x: bool,
    t_trans_min: float,
    sobretiro_cp_pct: float,
    max_tasa_abs_min: float,
    factor_tasa_clinica: float,
    paso_tasa_clinica: float,
    c_max_co: float,
    cp_max_abs: Optional[float] = None,
    t_max_global: float = T_MAX_SIM_MIN,
    dt: float = 0.1,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], float]:
    """
    Transicion guiada sobre la isobola en Fase 2 (Seccion 4.3 del paper iTCI):
    Ajusta el co-agente en sub-tramos cortos causales (cuantizados en mL/h) para que
    E_AB(Ce_x(t), Ce_y(t)) permanezca pegado a la isobola objetivo mientras el farmaco
    guia/lento transita hacia su nueva concentracion, evitando valles de efecto.
    """
    Phi, Gamma = pk_co.discretizar(dt)
    es_ind = bool(getattr(sup_f2, 'es_indice', False))
    tgt_val = float(p_target_f2) if es_ind else float(p_target_f2) * 100.0

    def _inv_iso(c_guide: float) -> float:
        lo, hi = 0.0, float(c_max_co)
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            val = float(np.asarray(
                sup_f2.probabilidad(mid, c_guide) if co_es_x else sup_f2.probabilidad(c_guide, mid),
                dtype=float
            ).ravel()[0])
            if es_ind:
                if val > tgt_val:
                    lo = mid
                else:
                    hi = mid
            else:
                if val < tgt_val:
                    lo = mid
                else:
                    hi = mid
        return float(np.clip(0.5 * (lo + hi), 0.15 * max(ce_obj2_co, 0.2), c_max_co))

    t_win = float(max(6.0, min(18.0, t_trans_min + 3.0)))
    paso_tr = 1.5 if t_win <= 10.0 else 2.0
    cortes: List[float] = []
    t_c = round(t_inicio + paso_tr, 1)
    while t_c < min(t_inicio + t_win, t_max_global - 10.0) - 1e-6:
        cortes.append(t_c)
        t_c = round(t_c + paso_tr, 1)
    for off in (t_win, 25.0, 45.0, 90.0, 180.0, 360.0, 720.0, 1080.0):
        c = round(t_inicio + off, 1)
        if c >= t_max_global - 10.0:
            continue
        if not cortes or c >= cortes[-1] + 2.5:
            cortes.append(float(c))

    puntos = [float(t_inicio)] + cortes + [float(t_max_global)]
    bloques = [(puntos[i], puntos[i + 1]) for i in range(len(puntos) - 1)]
    max_tasa_clin = max_tasa_abs_min * factor_tasa_clinica

    x_actual = x_ini_co.copy()
    perfs_abs: List[Tuple[float, float, float]] = []
    perfs_clin: List[Tuple[float, float, float]] = []
    t_pausa_tot = 0.0

    for idx_b, (a, b) in enumerate(bloques):
        en_trans = (a < t_inicio + t_win - 1e-6)
        if en_trans:
            # Muestrear el extremo mas conservador del tramo del guia para no generar valles
            k_a = min(len(t_grid) - 1, max(0, int(round(a / dt))))
            k_m = min(len(t_grid) - 1, max(0, int(round((0.5 * (a + b)) / dt))))
            c_g = min(float(ce_guide_grid[k_a]), float(ce_guide_grid[k_m]))
            ce_b = _inv_iso(c_g)
        else:
            ce_b = float(ce_obj2_co)

        techo_cp_b = ce_b * (1.0 + max(0.0, sobretiro_cp_pct) / 100.0)
        if cp_max_abs is not None and float(cp_max_abs) > 0.0:
            techo_cp_b = min(techo_cp_b, float(cp_max_abs))

        a_eff = float(a)
        ce_ini = float(x_actual[3])
        tol_d = max(0.03, 0.02 * max(ce_b, 1.0))
        if ce_ini > ce_b + tol_d:
            pasos_p, x_tras = pk_co.calcular_pausa_tci_anticipada(
                x_ini=x_actual, ce_obj_bajo=ce_b,
                factor_clin=factor_tasa_clinica, paso_clin=paso_tasa_clinica,
                max_pausa_min=min(b - a, 10.0), dt=dt
            )
            tp = round(pasos_p * dt, 1)
            if tp >= 0.2 and (a + tp) < (b - 0.2):
                a_p = round(a + tp, 1)
                perfs_abs.append((a, a_p, 0.0))
                perfs_clin.append((a, a_p, 0.0))
                x_actual = x_tras.copy()
                a_eff = a_p
                t_pausa_tot += tp
            elif tp >= (b - a) - 0.2:
                # Todo el sub-bloque en pausa para bajar sin sobrepasar la isobola
                n_p = max(1, int(round((b - a) / dt)))
                for _ in range(n_p):
                    x_actual = Phi @ x_actual
                perfs_abs.append((a, b, 0.0))
                perfs_clin.append((a, b, 0.0))
                t_pausa_tot += (b - a)
                continue

        n_steps = max(1, int(round((b - a_eff) / dt)))
        x_free = x_actual.copy()
        x_unit = np.zeros(4, dtype=float)
        ce_free = np.zeros(n_steps, dtype=float)
        ce_unit = np.zeros(n_steps, dtype=float)
        cp_free = np.zeros(n_steps, dtype=float)
        cp_unit = np.zeros(n_steps, dtype=float)
        for i in range(n_steps):
            x_free = Phi @ x_free
            x_unit = Phi @ x_unit + Gamma
            cp_free[i] = x_free[0] / pk_co.v1
            ce_free[i] = x_free[3]
            cp_unit[i] = x_unit[0] / pk_co.v1
            ce_unit[i] = x_unit[3]

        num = float(np.dot(ce_unit, ce_b - ce_free))
        den = float(np.dot(ce_unit, ce_unit)) + 1e-12
        r_abs = float(np.clip(num / den, 0.0, max_tasa_abs_min))
        r_clin = float(np.clip(redondear_paso(r_abs * factor_tasa_clinica, paso_tasa_clinica), 0.0, max_tasa_clin))
        r_abs = r_clin / factor_tasa_clinica

        cp_ini_b = float(x_actual[0] / pk_co.v1)
        while r_clin > paso_tasa_clinica:
            excede_cp = _excede_techo_cp_sin_castigar_heredado(
                cp_free + r_abs * cp_unit, cp_ini_b, techo_cp_b * 1.02
            )
            if not excede_cp:
                break
            r_clin = round(r_clin - paso_tasa_clinica, 6)
            r_abs = r_clin / factor_tasa_clinica

        x_actual = x_free + r_abs * x_unit
        if perfs_clin and abs(perfs_clin[-1][2] - r_clin) < 1e-9:
            perfs_abs[-1] = (perfs_abs[-1][0], b, r_abs)
            perfs_clin[-1] = (perfs_clin[-1][0], b, r_clin)
        else:
            perfs_abs.append((a_eff, b, r_abs))
            perfs_clin.append((a_eff, b, r_clin))

    return perfs_abs, perfs_clin, round(t_pausa_tot, 1)


def resolver_objetivo_interaccion(
    paciente: Paciente,
    superficie: SuperficieGreco,
    cfg: ConfigPlan,
    dt: float = 0.1,
    pk_prop_custom: Optional[ModeloPK] = None,
    pk_remi_custom: Optional[ModeloPK] = None,
    dil_prop_ug_ml: float = 10000.0,
    dil_remi_ug_ml: float = 20.0
) -> ResultadoPlan:
    """Resuelve el plan maestro causal (0 a 1440 min) para cualquier pareja IV+IV."""
    fx = getattr(cfg, 'farmaco_x', 'Propofol')
    fy = getattr(cfg, 'farmaco_y', 'Remifentanilo')
    pk_p = pk_prop_custom if pk_prop_custom is not None else _crear_pk_fallback_iv(fx, paciente)
    pk_r = pk_remi_custom if pk_remi_custom is not None else _crear_pk_fallback_iv(fy, paciente)
    superficie.edad_ref = float(paciente.edad)
    usa_et_f1 = _modelo_usa_etsev(superficie.nombre)
    if getattr(pk_p, 'es_gas', False):
        pk_p.objetivo_en_et = usa_et_f1
    if getattr(pk_r, 'es_gas', False):
        pk_r.objetivo_en_et = usa_et_f1

    modo_itci = str(getattr(cfg, 'modo_itci', 'efecto'))
    if modo_itci == 'concentracion':
        ce_p_obj = max(0.01, float(cfg.ce_x_obj_manual if cfg.ce_x_obj_manual is not None else 3.0))
        ce_r_obj = max(0.01, float(cfg.ce_y_obj_manual if cfg.ce_y_obj_manual is not None else 4.0))
        p_res_f1 = float(np.asarray(superficie.probabilidad(ce_p_obj, ce_r_obj), dtype=float).ravel()[0])
        sugeridos = {}
    else:
        cp_f, cr_f, sugeridos = obtener_isobola_factible(
            paciente, superficie, cfg, pk_prop_custom=pk_p, pk_remi_custom=pk_r
        )
        idx_f = (np.clip(cfg.pct_opioide, 0.0, 100.0) / 100.0) * (len(cr_f) - 1)
        i0 = int(np.floor(idx_f))
        i1 = min(len(cr_f) - 1, i0 + 1)
        w = idx_f - i0
        ce_p_obj = float(cp_f[i0] * (1 - w) + cp_f[i1] * w)
        ce_r_obj = float(cr_f[i0] * (1 - w) + cr_f[i1] * w)
        p_res_f1 = float(cfg.p_target if getattr(superficie, 'es_indice', False) else cfg.p_target * 100.0)

    fac_p_val, paso_p = _diseno_fac_paso_iv(fx, cfg.unidad_prop, paciente.peso, dil_prop_ug_ml)
    fac_r_val, paso_r = _diseno_fac_paso_iv(fy, cfg.unidad_remi, paciente.peso, dil_remi_ug_ml)

    ov_p = cfg.sobretiro_cp_pct_prop if cfg.sobretiro_cp_pct_prop is not None else cfg.sobretiro_cp_pct
    ov_r = cfg.sobretiro_cp_pct_remi if cfg.sobretiro_cp_pct_remi is not None else cfg.sobretiro_cp_pct
    max_tasa_p_int = min(
        _tasa_max_interna_iv(fx, cfg.max_tasa_prop_mg_kg_h, paciente.peso),
        _flujo_max_interno_iv(fx, getattr(cfg, 'flujo_max_ml_h_prop', 1200.0), dil_prop_ug_ml)
    )
    max_tasa_r_int = min(
        _tasa_max_interna_iv(fy, cfg.max_tasa_remi_ug_kg_min, paciente.peso),
        _flujo_max_interno_iv(fy, getattr(cfg, 'flujo_max_ml_h_remi', 1200.0), dil_remi_ug_ml)
    )

    if getattr(pk_p, 'es_gas', False):
        perfs_p_abs, perfs_p_clin = pk_p.disenar_tramos_causales(
            ce_obj=ce_p_obj, t_llegada_min=cfg.t_llegada_min,
            max_pasos=cfg.n_inf_prop, sobretiro_pct=ov_p,
            val_max=float(cfg.max_tasa_prop_mg_kg_h),
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
    else:
        perfs_p_abs, _ = _disenar_infusiones_causales(
            pk=pk_p, ce_obj=ce_p_obj, t_llegada_min=cfg.t_llegada_min,
            max_pasos=cfg.n_inf_prop, sobretiro_cp_pct=ov_p,
            max_tasa_abs_min=max_tasa_p_int,
            factor_tasa_clinica=fac_p_val, paso_tasa_clinica=paso_p,
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
        perfs_p_clin = _convertir_perfs_a_unidad(perfs_p_abs, fx, cfg.unidad_prop, paciente.peso, dil_prop_ug_ml)
    if getattr(pk_r, 'es_gas', False):
        perfs_r_abs, perfs_r_clin = pk_r.disenar_tramos_causales(
            ce_obj=ce_r_obj, t_llegada_min=cfg.t_llegada_min,
            max_pasos=cfg.n_inf_remi, sobretiro_pct=ov_r,
            val_max=float(cfg.max_tasa_remi_ug_kg_min),
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
    else:
        perfs_r_abs, _ = _disenar_infusiones_causales(
            pk=pk_r, ce_obj=ce_r_obj, t_llegada_min=cfg.t_llegada_min,
            max_pasos=cfg.n_inf_remi, sobretiro_cp_pct=ov_r,
            max_tasa_abs_min=max_tasa_r_int,
            factor_tasa_clinica=fac_r_val, paso_tasa_clinica=paso_r,
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
        perfs_r_clin = _convertir_perfs_a_unidad(perfs_r_abs, fy, cfg.unidad_remi, paciente.peso, dil_remi_ug_ml)

    t_grid = np.arange(0.0, T_MAX_SIM_MIN + dt * 0.5, dt)

    # Relevo dinamico (handover iTCI sin bolos) en Dobletes
    relevo_activo = False
    relevo_meta_prop: Optional[List[Tuple[float, float, float]]] = None
    relevo_meta_remi: Optional[List[Tuple[float, float, float]]] = None
    if bool(getattr(cfg, 'relevo_dinamico', False)) and modo_itci == 'efecto':
        gas_p = bool(getattr(pk_p, 'es_gas', False))
        gas_r = bool(getattr(pk_r, 'es_gas', False))
        fast_side = None
        if not gas_p and gas_r:
            fast_side = 'x'
        elif gas_p and not gas_r:
            fast_side = 'y'
        elif (not gas_p) and (not gas_r):
            fast_side = 'x' if float(getattr(pk_p, 'ke0', 0.2)) >= float(getattr(pk_r, 'ke0', 0.2)) else 'y'

        if fast_side is not None:
            cp_p0, ce_p0, _ = pk_p.simular_con_estados(t_grid, perfs_p_abs)
            cp_r0, ce_r0, _ = pk_r.simular_con_estados(t_grid, perfs_r_abs)
            s_p0 = cp_p0 if (gas_p and usa_et_f1) else ce_p0
            s_r0 = cp_r0 if (gas_r and usa_et_f1) else ce_r0
            es_ind_s = bool(getattr(superficie, 'es_indice', False))
            tgt_val = float(cfg.p_target) if es_ind_s else float(cfg.p_target) * 100.0
            i_ll = min(len(t_grid) - 1, max(1, int(round(cfg.t_llegada_min / dt))))
            p_ll = float(np.asarray(superficie.probabilidad(s_p0[i_ll], s_r0[i_ll]), dtype=float).ravel()[0])
            falta_ef = (p_ll > tgt_val + 2.0) if es_ind_s else (p_ll < tgt_val - 2.0)

            if falta_ef:
                def _resolver_1d_dob(c_slow: float, solve_x: bool, c_ss: float, c_max: float) -> float:
                    lo, hi = 0.0, float(c_max)
                    for _ in range(22):
                        mid = 0.5 * (lo + hi)
                        val = float(np.asarray(
                            superficie.probabilidad(mid, c_slow) if solve_x else superficie.probabilidad(c_slow, mid),
                            dtype=float
                        ).ravel()[0])
                        if es_ind_s:
                            if val > tgt_val:
                                lo = mid
                            else:
                                hi = mid
                        else:
                            if val < tgt_val:
                                lo = mid
                            else:
                                hi = mid
                    return float(np.clip(0.5 * (lo + hi), 0.5 * c_ss, min(2.3 * c_ss, c_max)))

                if fast_side == 'x':
                    c_max_x = max(ce_p_obj * 2.4, float(META_IV_OBJ[fx].get('ce_xlim_iso', 10.0)))
                    def _fn_x(a, b, idx_b):
                        t_ref = b if idx_b == 0 else 0.5 * (a + b)
                        k_r = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                        return _resolver_1d_dob(float(s_r0[k_r]), True, ce_p_obj, c_max_x)
                    relevo_meta_prop = []
                    perfs_p_abs, _ = _disenar_infusiones_relevo_causal(
                        pk=pk_p, ce_obj_fn=_fn_x, ce_ss=ce_p_obj, t_llegada_min=cfg.t_llegada_min,
                        max_pasos=cfg.n_inf_prop, sobretiro_cp_pct=ov_p,
                        max_tasa_abs_min=max_tasa_p_int,
                        factor_tasa_clinica=fac_p_val, paso_tasa_clinica=paso_p,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, out_meta=relevo_meta_prop
                    )
                    perfs_p_clin = _convertir_perfs_a_unidad(perfs_p_abs, fx, cfg.unidad_prop, paciente.peso, dil_prop_ug_ml)
                    relevo_activo = True
                else:
                    c_max_y = max(ce_r_obj * 2.4, float(META_IV_OBJ[fy].get('ce_xlim_iso', 12.0)))
                    def _fn_y(a, b, idx_b):
                        t_ref = b if idx_b == 0 else 0.5 * (a + b)
                        k_p = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                        return _resolver_1d_dob(float(s_p0[k_p]), False, ce_r_obj, c_max_y)
                    relevo_meta_remi = []
                    perfs_r_abs, _ = _disenar_infusiones_relevo_causal(
                        pk=pk_r, ce_obj_fn=_fn_y, ce_ss=ce_r_obj, t_llegada_min=cfg.t_llegada_min,
                        max_pasos=cfg.n_inf_remi, sobretiro_cp_pct=ov_r,
                        max_tasa_abs_min=max_tasa_r_int,
                        factor_tasa_clinica=fac_r_val, paso_tasa_clinica=paso_r,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, out_meta=relevo_meta_remi
                    )
                    perfs_r_clin = _convertir_perfs_a_unidad(perfs_r_abs, fy, cfg.unidad_remi, paciente.peso, dil_remi_ug_ml)
                    relevo_activo = True

    ce_p_obj2 = None
    ce_r_obj2 = None
    t_pausa_p_f2 = 0.0
    t_pausa_r_f2 = 0.0
    f2_activa = bool(cfg.fase2_activa and (5.0 <= cfg.t_fase2_min < T_MAX_SIM_MIN - 5.0))
    _par_f2 = PAREJAS_OBJETIVO_IV.get((fx, fy), {})
    sup_f2 = _par_f2.get('modelos_mant', {}).get(
        cfg.sup_fase2_nombre,
        _par_f2.get('modelos_ind', {}).get(cfg.sup_fase2_nombre, TODAS_SUPERFICIES_OBJ.get(cfg.sup_fase2_nombre, superficie))
    )
    sup_f2.edad_ref = float(paciente.edad)
    usa_et_f2 = _modelo_usa_etsev(sup_f2.nombre) if f2_activa else usa_et_f1
    p_res_f2: Optional[float] = None
    p_target_f2_out: float = float(cfg.p_target_fase2)

    if f2_activa:
        t_f2 = float(cfg.t_fase2_min)
        t_lleg_f2 = float(cfg.t_llegada_f2_min) if getattr(cfg, 't_llegada_f2_min', None) is not None else float(cfg.t_llegada_min)
        p1_abs = filtrar_infusiones_hasta(perfs_p_abs, t_f2)
        p1_clin = filtrar_infusiones_hasta(perfs_p_clin, t_f2)
        r1_abs = filtrar_infusiones_hasta(perfs_r_abs, t_f2)
        r1_clin = filtrar_infusiones_hasta(perfs_r_clin, t_f2)

        t_pre = np.arange(0.0, t_f2 + dt * 0.5, dt)
        _, _, xp_pre = pk_p.simular_con_estados(t_pre, p1_abs)
        _, _, xr_pre = pk_r.simular_con_estados(t_pre, r1_abs)
        x_p_t2 = xp_pre[-1]
        x_r_t2 = xr_pre[-1]

        sup_f2.edad_ref = float(paciente.edad)
        if modo_itci == 'concentracion':
            ce_p_obj2 = max(0.01, float(cfg.ce_x_obj2_manual if cfg.ce_x_obj2_manual is not None else ce_p_obj))
            ce_r_obj2 = max(0.01, float(cfg.ce_y_obj2_manual if cfg.ce_y_obj2_manual is not None else ce_r_obj))
            p_res_f2 = float(np.asarray(sup_f2.probabilidad(ce_p_obj2, ce_r_obj2), dtype=float).ravel()[0])
            p_target_f2_out = p_res_f2 if getattr(sup_f2, 'es_indice', False) else float(np.clip(p_res_f2 / 100.0, 0.01, 0.999))
        else:
            cfg_f2 = ConfigPlan(
                p_target=cfg.p_target_fase2, t_llegada_min=cfg.t_llegada_min,
                pct_opioide=cfg.pct_opioide_fase2,
                max_tasa_prop_mg_kg_h=cfg.max_tasa_prop_mg_kg_h,
                max_tasa_remi_ug_kg_min=cfg.max_tasa_remi_ug_kg_min,
                farmaco_x=fx, farmaco_y=fy
            )
            cp_f2, cr_f2, _ = obtener_isobola_factible(
                paciente, sup_f2, cfg_f2, pk_prop_custom=pk_p, pk_remi_custom=pk_r
            )
            idx_f2 = (np.clip(cfg.pct_opioide_fase2, 0.0, 100.0) / 100.0) * (len(cr_f2) - 1)
            j0 = int(np.floor(idx_f2))
            j1 = min(len(cr_f2) - 1, j0 + 1)
            w2 = idx_f2 - j0
            ce_p_obj2 = float(cp_f2[j0] * (1 - w2) + cp_f2[j1] * w2)
            ce_r_obj2 = float(cr_f2[j0] * (1 - w2) + cr_f2[j1] * w2)
            p_res_f2 = float(cfg.p_target_fase2 if getattr(sup_f2, 'es_indice', False) else cfg.p_target_fase2 * 100.0)
            p_target_f2_out = float(cfg.p_target_fase2)

        if getattr(pk_p, 'es_gas', False):
            pk_p.objetivo_en_et = usa_et_f2
            p2_abs, p2_clin, t_pausa_p_f2 = pk_p.disenar_tramos_fase2_causales(
                x_ini=x_p_t2, t_inicio=t_f2, ce_obj2=ce_p_obj2,
                t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_prop,
                sobretiro_pct=ov_p, val_max=float(cfg.max_tasa_prop_mg_kg_h),
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
        else:
            p2_abs, _, t_pausa_p_f2 = _disenar_infusiones_fase2_causales(
                pk=pk_p, x_ini=x_p_t2, t_inicio=t_f2, ce_obj2=ce_p_obj2,
                t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_prop,
                sobretiro_cp_pct=ov_p, max_tasa_abs_min=max_tasa_p_int,
                factor_tasa_clinica=fac_p_val, paso_tasa_clinica=paso_p,
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
            p2_clin = _convertir_perfs_a_unidad(p2_abs, fx, cfg.unidad_prop, paciente.peso, dil_prop_ug_ml)
        if getattr(pk_r, 'es_gas', False):
            pk_r.objetivo_en_et = usa_et_f2
            r2_abs, r2_clin, t_pausa_r_f2 = pk_r.disenar_tramos_fase2_causales(
                x_ini=x_r_t2, t_inicio=t_f2, ce_obj2=ce_r_obj2,
                t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_remi,
                sobretiro_pct=ov_r, val_max=float(cfg.max_tasa_remi_ug_kg_min),
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
        else:
            r2_abs, _, t_pausa_r_f2 = _disenar_infusiones_fase2_causales(
                pk=pk_r, x_ini=x_r_t2, t_inicio=t_f2, ce_obj2=ce_r_obj2,
                t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_remi,
                sobretiro_cp_pct=ov_r, max_tasa_abs_min=max_tasa_r_int,
                factor_tasa_clinica=fac_r_val, paso_tasa_clinica=paso_r,
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
            r2_clin = _convertir_perfs_a_unidad(r2_abs, fy, cfg.unidad_remi, paciente.peso, dil_remi_ug_ml)

        perfs_p_abs = p1_abs + p2_abs
        perfs_p_clin = p1_clin + p2_clin
        perfs_r_abs = r1_abs + r2_abs
        perfs_r_clin = r1_clin + r2_clin

        if bool(getattr(cfg, 'transicion_isobola_f2', False)) and modo_itci == 'efecto':
            _gas_p_iso = bool(getattr(pk_p, 'es_gas', False))
            _gas_r_iso = bool(getattr(pk_r, 'es_gas', False))
            _co_side = None
            if (not _gas_p_iso) and _gas_r_iso:
                _co_side = 'x'
            elif _gas_p_iso and (not _gas_r_iso):
                _co_side = 'y'
            elif (not _gas_p_iso) and (not _gas_r_iso):
                _dx_iso = ce_p_obj2 - float(x_p_t2[3])
                _dy_iso = ce_r_obj2 - float(x_r_t2[3])
                if _dx_iso > 0.05 and _dy_iso < -0.05:
                    _co_side = 'y'
                elif _dy_iso > 0.05 and _dx_iso < -0.05:
                    _co_side = 'x'
                else:
                    _co_side = 'x' if float(getattr(pk_p, 'ke0', 0.2)) >= float(getattr(pk_r, 'ke0', 0.2)) else 'y'
            if _co_side == 'y':
                _cp_p_g, _ce_p_g, _ = pk_p.simular_con_estados(t_grid, perfs_p_abs)
                _s_p_g = _cp_p_g if (_gas_p_iso and usa_et_f2) else _ce_p_g
                _cmax_y_iso = max(ce_r_obj * 2.2, ce_r_obj2 * 2.2, float(META_IV_OBJ[fy].get('ce_xlim_iso', 12.0)))
                r2_abs, _, t_pausa_r_f2 = _disenar_transicion_isobola_f2(
                    pk_co=pk_r, x_ini_co=x_r_t2, t_inicio=t_f2, ce_obj2_co=ce_r_obj2,
                    ce_guide_grid=_s_p_g, t_grid=t_grid, sup_f2=sup_f2, p_target_f2=float(cfg.p_target_fase2),
                    co_es_x=False, t_trans_min=t_lleg_f2, sobretiro_cp_pct=ov_r,
                    max_tasa_abs_min=max_tasa_r_int, factor_tasa_clinica=fac_r_val,
                    paso_tasa_clinica=paso_r, c_max_co=_cmax_y_iso, t_max_global=T_MAX_SIM_MIN, dt=dt
                )
                r2_clin = _convertir_perfs_a_unidad(r2_abs, fy, cfg.unidad_remi, paciente.peso, dil_remi_ug_ml)
                perfs_r_abs = r1_abs + r2_abs
                perfs_r_clin = r1_clin + r2_clin
            elif _co_side == 'x':
                _cp_r_g, _ce_r_g, _ = pk_r.simular_con_estados(t_grid, perfs_r_abs)
                _s_r_g = _cp_r_g if (_gas_r_iso and usa_et_f2) else _ce_r_g
                _cmax_x_iso = max(ce_p_obj * 2.2, ce_p_obj2 * 2.2, float(META_IV_OBJ[fx].get('ce_xlim_iso', 10.0)))
                p2_abs, _, t_pausa_p_f2 = _disenar_transicion_isobola_f2(
                    pk_co=pk_p, x_ini_co=x_p_t2, t_inicio=t_f2, ce_obj2_co=ce_p_obj2,
                    ce_guide_grid=_s_r_g, t_grid=t_grid, sup_f2=sup_f2, p_target_f2=float(cfg.p_target_fase2),
                    co_es_x=True, t_trans_min=t_lleg_f2, sobretiro_cp_pct=ov_p,
                    max_tasa_abs_min=max_tasa_p_int, factor_tasa_clinica=fac_p_val,
                    paso_tasa_clinica=paso_p, c_max_co=_cmax_x_iso, t_max_global=T_MAX_SIM_MIN, dt=dt
                )
                p2_clin = _convertir_perfs_a_unidad(p2_abs, fx, cfg.unidad_prop, paciente.peso, dil_prop_ug_ml)
                perfs_p_abs = p1_abs + p2_abs
                perfs_p_clin = p1_clin + p2_clin
        elif bool(getattr(cfg, 'relevo_dinamico_f2', False)) and modo_itci == 'efecto':
            _gas_p2 = bool(getattr(pk_p, 'es_gas', False))
            _gas_r2 = bool(getattr(pk_r, 'es_gas', False))
            _fast_f2 = None
            if (not _gas_p2) and _gas_r2:
                _fast_f2 = 'x'
            elif _gas_p2 and (not _gas_r2):
                _fast_f2 = 'y'
            elif (not _gas_p2) and (not _gas_r2):
                _fast_f2 = 'x' if float(getattr(pk_p, 'ke0', 0.2)) >= float(getattr(pk_r, 'ke0', 0.2)) else 'y'

            if _fast_f2 is not None:
                _es_ind2 = bool(getattr(sup_f2, 'es_indice', False))
                _tgt2 = float(cfg.p_target_fase2) if _es_ind2 else float(cfg.p_target_fase2) * 100.0

                def _resolver_1d_dob_f2(c_slow: float, solve_x: bool, c_ss: float, c_max: float) -> float:
                    lo, hi = 0.0, float(c_max)
                    for _ in range(22):
                        mid = 0.5 * (lo + hi)
                        val = float(np.asarray(
                            sup_f2.probabilidad(mid, c_slow) if solve_x else sup_f2.probabilidad(c_slow, mid),
                            dtype=float
                        ).ravel()[0])
                        if _es_ind2:
                            if val > _tgt2:
                                lo = mid
                            else:
                                hi = mid
                        else:
                            if val < _tgt2:
                                lo = mid
                            else:
                                hi = mid
                    return float(np.clip(0.5 * (lo + hi), 0.5 * c_ss, min(2.0 * c_ss, c_max)))

                if _fast_f2 == 'x':
                    _cp_r2, _ce_r2, _ = pk_r.simular_con_estados(t_grid, perfs_r_abs)
                    _s_r2 = _cp_r2 if (_gas_r2 and usa_et_f2) else _ce_r2
                    _cmax_x2 = max(ce_p_obj2 * 2.2, float(META_IV_OBJ[fx].get('ce_xlim_iso', 10.0)))
                    def _fn_x2(a, b, idx_b):
                        t_ref = a + (0.65 if idx_b == 0 else 0.5) * (b - a)
                        k_r = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                        return _resolver_1d_dob_f2(float(_s_r2[k_r]), True, ce_p_obj2, _cmax_x2)
                    p2_abs, _, t_pausa_p_f2 = _disenar_infusiones_fase2_causales(
                        pk=pk_p, x_ini=x_p_t2, t_inicio=t_f2, ce_obj2=ce_p_obj2,
                        t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_prop,
                        sobretiro_cp_pct=ov_p, max_tasa_abs_min=max_tasa_p_int,
                        factor_tasa_clinica=fac_p_val, paso_tasa_clinica=paso_p,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=_fn_x2
                    )
                    p2_clin = _convertir_perfs_a_unidad(p2_abs, fx, cfg.unidad_prop, paciente.peso, dil_prop_ug_ml)
                    perfs_p_abs = p1_abs + p2_abs
                    perfs_p_clin = p1_clin + p2_clin
                else:
                    _cp_p2, _ce_p2, _ = pk_p.simular_con_estados(t_grid, perfs_p_abs)
                    _s_p2 = _cp_p2 if (_gas_p2 and usa_et_f2) else _ce_p2
                    _cmax_y2 = max(ce_r_obj2 * 2.2, float(META_IV_OBJ[fy].get('ce_xlim_iso', 12.0)))
                    def _fn_y2(a, b, idx_b):
                        t_ref = a + (0.65 if idx_b == 0 else 0.5) * (b - a)
                        k_p = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                        return _resolver_1d_dob_f2(float(_s_p2[k_p]), False, ce_r_obj2, _cmax_y2)
                    r2_abs, _, t_pausa_r_f2 = _disenar_infusiones_fase2_causales(
                        pk=pk_r, x_ini=x_r_t2, t_inicio=t_f2, ce_obj2=ce_r_obj2,
                        t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_remi,
                        sobretiro_cp_pct=ov_r, max_tasa_abs_min=max_tasa_r_int,
                        factor_tasa_clinica=fac_r_val, paso_tasa_clinica=paso_r,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=_fn_y2
                    )
                    r2_clin = _convertir_perfs_a_unidad(r2_abs, fy, cfg.unidad_remi, paciente.peso, dil_remi_ug_ml)
                    perfs_r_abs = r1_abs + r2_abs
                    perfs_r_clin = r1_clin + r2_clin

    cp_p, ce_p, x_p = pk_p.simular_con_estados(t_grid, perfs_p_abs)
    cp_r, ce_r, x_r = pk_r.simular_con_estados(t_grid, perfs_r_abs)
    sx_f1 = cp_p if (getattr(pk_p, 'es_gas', False) and usa_et_f1) else ce_p
    sy_f1 = cp_r if (getattr(pk_r, 'es_gas', False) and usa_et_f1) else ce_r
    p_ef = superficie.probabilidad(sx_f1, sy_f1)
    if f2_activa:
        mask_f2 = t_grid >= cfg.t_fase2_min - 1e-6
        sx_f2 = cp_p if (getattr(pk_p, 'es_gas', False) and usa_et_f2) else ce_p
        sy_f2 = cp_r if (getattr(pk_r, 'es_gas', False) and usa_et_f2) else ce_r
        p_ef[mask_f2] = sup_f2.probabilidad(sx_f2[mask_f2], sy_f2[mask_f2])

    return ResultadoPlan(
        ce_prop_obj=ce_p_obj, ce_remi_obj=ce_r_obj, pct_opioide_usado=cfg.pct_opioide,
        puntos_sugeridos=sugeridos, inf_prop_clin=perfs_p_clin,
        inf_remi_clin=perfs_r_clin, unidad_prop=cfg.unidad_prop, unidad_remi=cfg.unidad_remi,
        t=t_grid, cp_prop=cp_p, ce_prop=ce_p, cp_remi=cp_r, ce_remi=ce_r, prob_efecto=p_ef,
        x_prop=x_p, x_remi=x_r, pk_prop=pk_p, pk_remi=pk_r,
        fase2_activa=f2_activa, t_fase2_min=(float(cfg.t_fase2_min) if f2_activa else 0.0),
        sup_fase2_nombre=(sup_f2.nombre if f2_activa else ''),
        p_target_fase2=(p_target_f2_out if f2_activa else 0.0),
        pct_opioide_fase2=(cfg.pct_opioide_fase2 if f2_activa else 0.0),
        ce_prop_obj2=ce_p_obj2, ce_remi_obj2=ce_r_obj2,
        t_pausa_p_f2=t_pausa_p_f2, t_pausa_r_f2=t_pausa_r_f2,
        farmaco_x=fx, farmaco_y=fy,
        modo_itci=modo_itci, p_efectivo_f1=p_res_f1, p_efectivo_f2=p_res_f2,
        relevo_meta_prop=relevo_meta_prop, relevo_meta_remi=relevo_meta_remi
    )


def filtrar_infusiones_hasta(
    infusiones: List[Tuple[float, float, float]],
    t_vista: float
) -> List[Tuple[float, float, float]]:
    """Devuelve solo los escalones que inician antes de t_vista (sin alterar ninguno)."""
    activas = []
    for a, b, r in infusiones:
        if a < t_vista - 1e-6:
            activas.append((a, min(b, t_vista), r))
    return activas


# =============================================================================
# 5. GRÁFICAS APILADAS COMPARTIENDO EJE DE TIEMPO + RESUMEN INSTANTÁNEO
# =============================================================================
ESTRATEGIAS_DESPERTAR = [
    'Suspender ambos (Propo = 0, Remi = 0)',
    'Extubacion despierto (Propo = 0, Remi titulado)',
]


def calcular_despertar_en(
    paciente: Paciente,
    superficie: SuperficieGreco,
    res: ResultadoPlan,
    t_vista: float,
    modelo_despertar: str = 'Probabilidad de Recuperar la Conciencia (Bouillon 2004)',
    estrategia: str = 'Suspender ambos (Propo = 0, Remi = 0)',
    ce_remi_extub: float = 2.5,
    dur_lavado: float = 40.0,
    dial_lavado_gas: float = 0.0,
    fgf_lavado_gas: float = 12.0
) -> Dict[str, object]:
    """Calcula al instante el lavado y despertar (50% y 80%) con suspension total o extubacion despierto."""
    dt = float(res.t[1] - res.t[0])
    idx = int(np.clip(round(t_vista / dt), 0, len(res.t) - 1))
    fx = getattr(res, 'farmaco_x', 'Propofol')
    fy = getattr(res, 'farmaco_y', 'Remifentanilo')
    _par_lav = PAREJAS_OBJETIVO_IV.get((fx, fy), {})
    _tit_cfg = _par_lav.get('titulado_desp', None)
    es_extub = bool(str(estrategia or '').startswith('Extubacion') and (_tit_cfg in (fx, fy)))
    titulado_eje = ('x' if _tit_cfg == fx else 'y') if es_extub else None
    farmaco_titulado = _tit_cfg if es_extub else None
    t_pausa_r = 0.0
    tasa_r_extub = 0.0

    if es_extub and titulado_eje == 'x':
        dil_x_ext = float(getattr(res, 'dil_prop_ug_ml', META_IV_OBJ[fx]['dil_def']))
        fac_x_ext, paso_x = _diseno_fac_paso_iv(fx, res.unidad_prop, paciente.peso, dil_x_ext)
        t_rel, cp_p_l, ce_p_l, t_pausa_r, tasa_r_extub = res.pk_prop.simular_descenso_a_objetivo(
            res.x_prop[idx], ce_obj_bajo=ce_remi_extub,
            factor_clin=fac_x_ext, paso_clin=paso_x,
            duracion_min=dur_lavado, dt=dt
        )
        fac_x_disp, _, dec_x_disp = _factor_unidad_iv(fx, res.unidad_prop, paciente.peso, dil_x_ext)
        tasa_r_extub = round((float(tasa_r_extub) / max(fac_x_ext, 1e-12)) * fac_x_disp, dec_x_disp)
    elif getattr(res.pk_prop, 'es_gas', False):
        t_rel, cp_p_l, ce_p_l = res.pk_prop.simular_lavado(
            res.x_prop[idx], duracion_min=dur_lavado, dt=dt,
            dial_lavado=dial_lavado_gas, fgf_lavado=fgf_lavado_gas
        )
    else:
        t_rel, cp_p_l, ce_p_l = res.pk_prop.simular_lavado(res.x_prop[idx], duracion_min=dur_lavado, dt=dt)

    if es_extub and titulado_eje == 'y':
        dil_r_ext = float(getattr(res, 'dil_remi_ug_ml', META_IV_OBJ[fy]['dil_def']))
        fac_r_ext, paso_r = _diseno_fac_paso_iv(fy, res.unidad_remi, paciente.peso, dil_r_ext)
        _, cp_r_l, ce_r_l, t_pausa_r, tasa_r_extub = res.pk_remi.simular_descenso_a_objetivo(
            res.x_remi[idx], ce_obj_bajo=ce_remi_extub,
            factor_clin=fac_r_ext, paso_clin=paso_r,
            duracion_min=dur_lavado, dt=dt
        )
        fac_r_disp, _, dec_r_disp = _factor_unidad_iv(fy, res.unidad_remi, paciente.peso, dil_r_ext)
        tasa_r_extub = round((float(tasa_r_extub) / max(fac_r_ext, 1e-12)) * fac_r_disp, dec_r_disp)
    elif getattr(res.pk_remi, 'es_gas', False):
        _, cp_r_l, ce_r_l = res.pk_remi.simular_lavado(
            res.x_remi[idx], duracion_min=dur_lavado, dt=dt,
            dial_lavado=dial_lavado_gas, fgf_lavado=fgf_lavado_gas
        )
    else:
        _, cp_r_l, ce_r_l = res.pk_remi.simular_lavado(res.x_remi[idx], duracion_min=dur_lavado, dt=dt)

    t_abs = t_vista + t_rel
    sup_lav = (_par_lav.get('modelos_mant', {}).get(
                   res.sup_fase2_nombre,
                   _par_lav.get('modelos_ind', {}).get(res.sup_fase2_nombre, TODAS_SUPERFICIES_OBJ.get(res.sup_fase2_nombre, superficie))
               ) if (res.fase2_activa and t_vista >= res.t_fase2_min - 1e-6) else superficie)
    sup_lav.edad_ref = float(paciente.edad)
    p_ef_l = sup_lav.probabilidad(ce_p_l, ce_r_l)
    _mod_s = str(modelo_despertar or '')
    tiene_modelo_desp = bool(_mod_s and (_mod_s.startswith('Indice ') or (_mod_s in MODELOS_DESPERTAR)))
    if tiene_modelo_desp:
        if _mod_s.startswith('Indice '):
            p_ror_l = np.asarray(
                evaluar_interaccion_multi(f"{fx} + {fy} — {_mod_s}", ce_p_l, ce_r_l, paciente.edad),
                dtype=float
            )
            _u50_d = 50.0 if ('PSI' in _mod_s or 'NSRI' in _mod_s) else 60.0
            _u80_d = 80.0
        else:
            fn_desp = MODELOS_DESPERTAR[_mod_s]
            p_ror_l = np.asarray(fn_desp(ce_p_l, ce_r_l, paciente.edad), dtype=float)
            _u50_d, _u80_d = 50.0, 80.0
        c50 = np.where(p_ror_l >= _u50_d)[0]
        c80 = np.where(p_ror_l >= _u80_d)[0]
        t_d50 = float(t_rel[c50[0]]) if len(c50) > 0 else None
        i_50 = int(c50[0]) if len(c50) > 0 else None
        t_d80 = float(t_rel[c80[0]]) if len(c80) > 0 else None
        i_80 = int(c80[0]) if len(c80) > 0 else None
    else:
        p_ror_l = None
        t_d50, i_50, t_d80, i_80 = None, None, None, None

    return {
        'modelo': _mod_s,
        'tiene_modelo_desp': tiene_modelo_desp,
        'estrategia': estrategia,
        'es_extub': es_extub,
        'titulado_eje': titulado_eje,
        'farmaco_titulado': farmaco_titulado,
        'ce_remi_extub': ce_remi_extub,
        't_pausa_r': t_pausa_r,
        'tasa_r_extub': tasa_r_extub,
        't_abs': t_abs, 't_rel': t_rel,
        'cp_p': cp_p_l, 'ce_p': ce_p_l,
        'cp_r': cp_r_l, 'ce_r': ce_r_l,
        'in_p': getattr(res.pk_prop, '_last_lavado_in', None),
        'in_r': getattr(res.pk_remi, '_last_lavado_in', None),
        'p_ef': p_ef_l, 'p_ror': p_ror_l,
        't_desp_50': t_d50,
        'idx_50': i_50,
        't_desp_80': t_d80,
        'idx_80': i_80,
    }


def _tag_indice_sup(sup) -> str:
    """Devuelve la etiqueta exacta del indice (NSRI, PSI-2, SE, RE, BIS) o '' si es probabilidad."""
    if sup is None or not bool(getattr(sup, 'es_indice', False)):
        return ''
    sn = str(getattr(sup, 'nombre', ''))
    if 'NSRI' in sn:
        return 'NSRI'
    if 'PSI' in sn:
        return 'PSI-2'
    if 'Indice SE' in sn:
        return 'SE'
    if 'Indice RE' in sn:
        return 'RE'
    return 'BIS'


def _evaluar_peeg_nsri_en_punto(peeg_modo: Optional[str], ce_x: float, ce_y: float, edad: float) -> Dict[str, float]:
    """Evalua los indices pEEG / NSRI proyectados en un punto exacto (Ce_X, Ce_Y)."""
    if peeg_modo not in ('PR', 'PF', 'SR', 'PS'):
        return {}
    FM = FarmacoMatematica
    cx = float(ce_x)
    cy = float(ce_y)
    ed = float(edad)
    def _s(v):
        return float(np.asarray(v, dtype=float).ravel()[0])
    if peeg_modo == 'PR':
        return {
            'BIS Bouillon':  _s(FM.bouillon_2004_bis(cx, cy)),
            'BIS Jeleazcov': _s(FM.jeleazcov_2008_bis(cx, cy, 0.0)),
            'PSI-2':         _s(FM.kuizenga_2019_prob(cx, 'Propofol', 'PSI', cy)),
            'NSRI':          _s(FM.hannivoort_2016_nsri(0.0, cx, cy)),
        }
    if peeg_modo == 'PF':
        return {
            'BIS Jeleazcov': _s(FM.jeleazcov_2008_bis(cx, 0.0, cy)),
            'BIS Wiczling':  _s(FM.wiczling_2016_bis(cx, cy)),
            'BIS Bienert':   _s(FM.bienert_2020_bis(cx, cy)),
        }
    if peeg_modo == 'SR':
        return {
            'BIS Manyam': _s(evaluar_interaccion_multi('Sevoflurano + Remifentanilo — Indice BIS (Manyam 2007)', cx, cy, ed)),
            'BIS Heyse':  _s(evaluar_interaccion_multi('Sevoflurano + Remifentanilo — Indice BIS pre-Laringoscopia (Heyse 2014)', cx, cy, ed)),
            'PSI-2':      _s(evaluar_interaccion_multi('Sevoflurano + Remifentanilo — Indice PSI-2 (Kuizenga 2019)', cx, cy, ed)),
            'NSRI':       _s(evaluar_interaccion_multi('Sevoflurano + Remifentanilo — Indice NSRI (Hannivoort 2016)', cx, cy, ed)),
        }
    if peeg_modo == 'PS':
        return {
            'NSRI': _s(evaluar_interaccion_multi('Propofol + Sevoflurano — Indice NSRI (Hannivoort 2016)', cx, cy, ed)),
        }
    return {}


def imprimir_esquema_hasta(paciente: Paciente, superficie: SuperficieGreco, cfg: ConfigPlan,
                           res: ResultadoPlan, t_vista: float, simular_despertar: bool = False,
                           t_corte: Optional[float] = None,
                           modelo_despertar: str = 'Probabilidad de Recuperar la Conciencia (Bouillon 2004)',
                           estrategia_despertar: str = 'Suspender ambos (Propo = 0, Remi = 0)',
                           ce_remi_extub: float = 2.5,
                           dial_lavado_gas: float = 0.0,
                           fgf_lavado_gas: float = 12.0):
    fx = getattr(res, 'farmaco_x', 'Propofol')
    fy = getattr(res, 'farmaco_y', 'Remifentanilo')
    ux_c = str(META_IV_OBJ[fx]['conc_u'])
    uy_c = str(META_IV_OBJ[fy]['conc_u'])
    par_cfg = PAREJAS_OBJETIVO_IV.get((fx, fy), PAREJAS_OBJETIVO_IV[('Propofol', 'Remifentanilo')])
    tag_ind1 = _tag_indice_sup(superficie)
    es_ind1 = bool(tag_ind1)
    _sup_f2_imp = par_cfg['modelos_mant'].get(getattr(res, 'sup_fase2_nombre', ''), superficie) if getattr(res, 'fase2_activa', False) else superficie
    tag_ind2 = _tag_indice_sup(_sup_f2_imp)
    es_ind2 = bool(tag_ind2)
    es_ind = es_ind1
    decr = bool(getattr(superficie, 'decrece_con_x', False))
    tiene_desp = bool(simular_despertar and (par_cfg['modelos_desp'] or par_cfg.get('estrategias_desp')))

    t_corte_ef = float(t_corte) if (tiene_desp and t_corte is not None) else t_vista
    t_activo_fin = min(t_vista, t_corte_ef) if tiene_desp else t_vista

    mask = res.t <= t_activo_fin + 1e-6
    t_v = res.t[mask]
    p_ef = res.prob_efecto[mask]
    cp_p = res.cp_prop[mask]
    cp_r = res.cp_remi[mask]
    ce_p = res.ce_prop[mask]
    ce_r = res.ce_remi[mask]

    _es_conc_m = (getattr(res, 'modo_itci', 'efecto') == 'concentracion')
    if _es_conc_m:
        val_meta = float(getattr(res, 'p_efectivo_f1', cfg.p_target if es_ind else cfg.p_target * 100.0))
    else:
        val_meta = float(cfg.p_target) if es_ind else float(cfg.p_target) * 100.0
    if decr:
        cruces = np.where(p_ef <= val_meta + 1.0)[0]
        t_alc = f"{float(t_v[cruces[0]]):.1f} min" if len(cruces) > 0 else "Aun descendiendo"
    else:
        cruces = np.where(p_ef >= val_meta - 0.5)[0]
        t_alc = f"{float(t_v[cruces[0]]):.1f} min" if len(cruces) > 0 else "Aun subiendo"
    mask_m = t_v >= max(cfg.t_llegada_min + 1.0, 6.0)
    p_mant = float(np.mean(p_ef[mask_m])) if np.any(mask_m) else float(np.mean(p_ef))
    ov_p = max(0.0, (float(np.max(cp_p)) / max(res.ce_prop_obj, 1e-6) - 1.0) * 100.0)
    ov_r = max(0.0, (float(np.max(cp_r)) / max(res.ce_remi_obj, 1e-6) - 1.0) * 100.0)

    _, _, dec_p = _factor_unidad_iv(fx, res.unidad_prop, paciente.peso, float(getattr(res, 'dil_prop_ug_ml', META_IV_OBJ[fx]['dil_def'])))
    _, _, dec_r = _factor_unidad_iv(fy, res.unidad_remi, paciente.peso, float(getattr(res, 'dil_remi_ug_ml', META_IV_OBJ[fy]['dil_def'])))
    t_lista = t_corte_ef if tiene_desp else t_vista
    inf_p_v = filtrar_infusiones_hasta(res.inf_prop_clin, t_lista)
    inf_r_v = filtrar_infusiones_hasta(res.inf_remi_clin, t_lista)

    _es_conc = (getattr(res, 'modo_itci', 'efecto') == 'concentracion')
    _p1_ef = float(getattr(res, 'p_efectivo_f1', cfg.p_target if es_ind else cfg.p_target * 100.0))
    _p2_ef = getattr(res, 'p_efectivo_f2', None)
    if _es_conc:
        meta1_s = f"{tag_ind1} {_p1_ef:.1f}" if es_ind1 else f"{_p1_ef:.1f}%"
        meta2_s = (f"{tag_ind2} {_p2_ef:.1f}" if es_ind2 else f"{_p2_ef:.1f}%") if _p2_ef is not None else meta1_s
        _modo_lbl = "iTCI Objetivo de Concentracion"
    else:
        meta1_s = f"{tag_ind1} {cfg.p_target:.0f}" if es_ind1 else f"{cfg.p_target*100:.0f}%"
        meta2_s = f"{tag_ind2} {res.p_target_fase2:.0f}" if es_ind2 else f"{res.p_target_fase2*100:.0f}%"
        _modo_lbl = "iTCI Objetivo de Efecto"

    print("=" * 88)
    print(f"ESQUEMA CAUSAL [{_modo_lbl}] — {fx} + {fy} (Ventana grafica: {t_vista:.0f} min | Paciente {paciente.peso:.0f} kg)")
    print("=" * 88)
    _vx1 = 'etSEV' if (getattr(res.pk_prop, 'es_gas', False) and _modelo_usa_etsev(superficie.nombre)) else 'Ce'
    _vy1 = 'etSEV' if (getattr(res.pk_remi, 'es_gas', False) and _modelo_usa_etsev(superficie.nombre)) else 'Ce'
    _opt_tag = " | Optimizacion co-agente: ACTIVA" if (bool(getattr(cfg, 'relevo_dinamico', False)) and str(getattr(cfg, 'modo_itci', 'efecto')) == 'efecto') else ""
    _mx_g = calcular_mac_inhalatorio_mapleson(paciente.edad, fx) if getattr(res.pk_prop, 'es_gas', False) else None
    _my_g = calcular_mac_inhalatorio_mapleson(paciente.edad, fy) if getattr(res.pk_remi, 'es_gas', False) else None
    _sx1 = f" ({res.ce_prop_obj / _mx_g:.2f} MAC)" if _mx_g else ""
    _sy1 = f" ({res.ce_remi_obj / _my_g:.2f} MAC)" if _my_g else ""
    print(f"1. Induccion : {_vx1} {fx} = {res.ce_prop_obj:.2f} {ux_c}{_sx1} | {_vy1} {fy} = {res.ce_remi_obj:.2f} {uy_c}{_sy1} ({superficie.nombre}, {meta1_s}){_opt_tag}")
    if res.fase2_activa and res.ce_prop_obj2 is not None and res.ce_remi_obj2 is not None:
        _vx2 = 'etSEV' if (getattr(res.pk_prop, 'es_gas', False) and _modelo_usa_etsev(res.sup_fase2_nombre)) else 'Ce'
        _vy2 = 'etSEV' if (getattr(res.pk_remi, 'es_gas', False) and _modelo_usa_etsev(res.sup_fase2_nombre)) else 'Ce'
        _sx2 = f" ({res.ce_prop_obj2 / _mx_g:.2f} MAC)" if _mx_g else ""
        _sy2 = f" ({res.ce_remi_obj2 / _my_g:.2f} MAC)" if _my_g else ""
        print(f"2. Mantenim. : Desde t={res.t_fase2_min:.0f} min -> {_vx2} {fx} = {res.ce_prop_obj2:.2f} {ux_c}{_sx2} | {_vy2} {fy} = {res.ce_remi_obj2:.2f} {uy_c}{_sy2} ({res.sup_fase2_nombre}, {meta2_s})")
    if es_ind1:
        _tag_m = tag_ind2 if (getattr(res, 'fase2_activa', False) and es_ind2) else tag_ind1
        print(f"Desempeno    : Llega a {meta1_s} en {t_alc} | {_tag_m} medio mant. = {p_mant:.1f} | Minimo {tag_ind1} = {float(np.min(p_ef)):.1f}")
    else:
        ext_lbl = f"Minimo P = {float(np.min(p_ef)):.1f}%" if decr else f"Pico P = {float(np.max(p_ef)):.1f}%"
        print(f"Desempeno    : Llega a {meta1_s} en {t_alc} | Media mant. = {p_mant:.1f}% | {ext_lbl}")
    print(f"Sobretiro Cp : {fx} +{ov_p:.0f}% sobre Ce* | {fy} +{ov_r:.0f}% sobre Ce*")
    lav = None
    if tiene_desp:
        lav = calcular_despertar_en(
            paciente, superficie, res, t_corte_ef,
            modelo_despertar=modelo_despertar, estrategia=estrategia_despertar,
            ce_remi_extub=ce_remi_extub, dur_lavado=max(40.0, t_vista - t_corte_ef),
            dial_lavado_gas=dial_lavado_gas, fgf_lavado_gas=fgf_lavado_gas
        )
        if lav['idx_50'] is not None:
            i50 = lav['idx_50']
            t50_s = (f"+{lav['t_desp_50']:.1f} min (t={t_corte_ef + lav['t_desp_50']:.1f}, "
                     f"Ce {fx} {lav['ce_p'][i50]:.2f} {ux_c}, Ce {fy} {lav['ce_r'][i50]:.2f} {uy_c})")
        else:
            t50_s = ">40 min"
        if lav['idx_80'] is not None:
            i80 = lav['idx_80']
            t80_s = (f"+{lav['t_desp_80']:.1f} min (t={t_corte_ef + lav['t_desp_80']:.1f}, "
                     f"Ce {fx} {lav['ce_p'][i80]:.2f} {ux_c}, Ce {fy} {lav['ce_r'][i80]:.2f} {uy_c})")
        else:
            t80_s = ">40 min"
        if lav.get('tiene_modelo_desp', False):
            print(f"3. Educcion  : Corte en t={t_corte_ef:.0f} min | {modelo_despertar} ({estrategia_despertar})")
            print(f"               50% en {t50_s}")
            print(f"               80% en {t80_s}")
        else:
            print(f"3. Educcion  : Corte en t={t_corte_ef:.0f} min | {estrategia_despertar} (sin modelo de despertar publicado)")
        if t_corte_ef >= t_vista:
            print(f"               (Nota: el corte t={t_corte_ef:.0f} min esta mas alla de la ventana grafica actual de {t_vista:.0f} min)")

    peeg_modo = par_cfg.get('peeg_modo', None)
    _tags_imp = {t for t in (tag_ind1, tag_ind2) if t}
    if peeg_modo in ('PR', 'PF', 'SR', 'PS') and len(t_v) > 0 and not (peeg_modo == 'PS' and 'NSRI' in _tags_imp):
        def _fmt_peeg(d_vals: Dict[str, float]) -> str:
            return " | ".join(f"{k} {v:.1f}" for k, v in d_vals.items())

        # a) Punto de mayor probabilidad de efecto (o menor BIS) en Induccion
        if res.fase2_activa and res.t_fase2_min > 0:
            m_ind_pk = t_v <= res.t_fase2_min + 1e-6
        else:
            m_ind_pk = np.ones_like(t_v, dtype=bool)
        idx_ind_pool = np.where(m_ind_pk)[0]
        if len(idx_ind_pool) > 0:
            p_sub = p_ef[idx_ind_pool]
            i_pk = int(idx_ind_pool[int(np.argmin(p_sub) if decr else np.argmax(p_sub))])
        else:
            i_pk = int(np.argmin(p_ef) if decr else np.argmax(p_ef))
        d_pk = _evaluar_peeg_nsri_en_punto(peeg_modo, ce_p[i_pk], ce_r[i_pk], paciente.edad)
        ef_pk_s = f"{tag_ind1} {p_ef[i_pk]:.1f}" if es_ind1 else f"P={p_ef[i_pk]:.1f}%"

        # b) Mantenimiento (Fase 2 si activa; si no, meseta estable de Induccion)
        if res.fase2_activa and res.ce_prop_obj2 is not None and res.ce_remi_obj2 is not None:
            m_f2_est = t_v >= (res.t_fase2_min + max(float(cfg.t_llegada_f2_min) if getattr(cfg, 't_llegada_f2_min', None) is not None else float(cfg.t_llegada_min), 3.0))
            if np.any(m_f2_est):
                cx_m = float(np.mean(ce_p[m_f2_est]))
                cy_m = float(np.mean(ce_r[m_f2_est]))
            else:
                cx_m = float(res.ce_prop_obj2)
                cy_m = float(res.ce_remi_obj2)
            lbl_m_src = f"Mant. Fase 2 (Ce {fx} {cx_m:.2f}, Ce {fy} {cy_m:.2f})"
        else:
            m_f1_est = t_v >= max(cfg.t_llegada_min + 1.0, 6.0)
            if np.any(m_f1_est):
                cx_m = float(np.mean(ce_p[m_f1_est]))
                cy_m = float(np.mean(ce_r[m_f1_est]))
            else:
                cx_m = float(res.ce_prop_obj)
                cy_m = float(res.ce_remi_obj)
            lbl_m_src = f"Mantenimiento (Ce {fx} {cx_m:.2f}, Ce {fy} {cy_m:.2f})"
        d_mant = _evaluar_peeg_nsri_en_punto(peeg_modo, cx_m, cy_m, paciente.edad)

        print("pEEG / NSRI  :")
        print(f"  Pico Inducc. (t={t_v[i_pk]:.1f}m, {ef_pk_s}, Ce {fx} {ce_p[i_pk]:.2f}, Ce {fy} {ce_r[i_pk]:.2f}): {_fmt_peeg(d_pk)}")
        print(f"  {lbl_m_src}: {_fmt_peeg(d_mant)}")
        if lav is not None:
            if lav['idx_50'] is not None:
                i50 = lav['idx_50']
                d_50 = _evaluar_peeg_nsri_en_punto(peeg_modo, lav['ce_p'][i50], lav['ce_r'][i50], paciente.edad)
                print(f"  Desp. 50%    (t={t_corte_ef + lav['t_desp_50']:.1f}m, +{lav['t_desp_50']:.1f}m): {_fmt_peeg(d_50)}")
            if lav['idx_80'] is not None:
                i80 = lav['idx_80']
                d_80 = _evaluar_peeg_nsri_en_punto(peeg_modo, lav['ce_p'][i80], lav['ce_r'][i80], paciente.edad)
                print(f"  Desp. 80%    (t={t_corte_ef + lav['t_desp_80']:.1f}m, +{lav['t_desp_80']:.1f}m): {_fmt_peeg(d_80)}")

    if getattr(res.pk_prop, 'es_gas', False):
        if getattr(res.pk_prop, 'es_pbpk', False):
            _fgf_s_x = f"FGF ind={res.pk_prop.fgf_ind_lmin:.1f} -> mant={res.pk_prop.fgf_lmin:.1f} L/min" if abs(getattr(res.pk_prop, 'fgf_ind_lmin', res.pk_prop.fgf_lmin) - res.pk_prop.fgf_lmin) > 1e-6 else f"FGF={res.pk_prop.fgf_lmin:.1f} L/min"
            print(f"\n{fx.upper()} (Vaporizador PBPK | {_fgf_s_x}, FR={res.pk_prop.fr_rpm:.0f} rpm, VT={res.pk_prop.tv_ml:.0f} mL):")
            _pref_x, _ux_s = "Dial", "%"
        else:
            print(f"\n{fx.upper()} (Control etSEV%):")
            _pref_x, _ux_s = "Tramo", "% Vol (et)"
    else:
        print(f"\n{fx.upper()} (eventos de bomba en {res.unidad_prop}):")
        _pref_x, _ux_s = "Infusion", res.unidad_prop
    num_p = 0
    prev_bp = 0.0
    for i, (a, b, r) in enumerate(inf_p_v, 1):
        if a > prev_bp + 0.05:
            _fp0 = f"{prev_bp:.1f}" if abs(prev_bp - round(prev_bp)) > 1e-3 else f"{prev_bp:.0f}"
            _fp1 = f"{a:.1f}" if abs(a - round(a)) > 1e-3 else f"{a:.0f}"
            _p_gap = "Pausa      " if getattr(res.pk_prop, 'es_gas', False) else "Pausa      "
            print(f"  {_p_gap}: {0.0:.{dec_p}f} {_ux_s}  (de {_fp0} a {_fp1} min - pausa de bomba)")
        fmt_a = f"{a:.1f}" if abs(a - round(a)) > 1e-3 else f"{a:.0f}"
        fmt_b = f"{b:.1f}" if abs(b - round(b)) > 1e-3 else f"{b:.0f}"
        if r <= 1e-9:
            _p_lbl = "Pausa      " if getattr(res.pk_prop, 'es_gas', False) else "Pausa      "
            print(f"  {_p_lbl}: {0.0:.{dec_p}f} {_ux_s}  (de {fmt_a} a {fmt_b} min - pausa / descenso)")
        else:
            num_p += 1
            if tiene_desp:
                tramo = f"de {fmt_a} a {fmt_b} min"
            else:
                tramo = f"desde {fmt_a} min en adelante" if (i == len(inf_p_v) and b >= t_vista - 0.05) else f"de {fmt_a} a {fmt_b} min"
            print(f"  {_pref_x} {num_p} : {r:.{dec_p}f} {_ux_s}  ({tramo})")
        prev_bp = max(prev_bp, b)
    if (not tiene_desp) and inf_p_v and prev_bp < t_vista - 0.05:
        _fc0 = f"{prev_bp:.1f}" if abs(prev_bp - round(prev_bp)) > 1e-3 else f"{prev_bp:.0f}"
        print(f"  Corte      : {0.0:.{dec_p}f} {_ux_s}  (de {_fc0} a {t_vista:.0f} min - bomba detenida)")
    if tiene_desp and lav is not None:
        if lav['es_extub'] and lav.get('titulado_eje') == 'x':
            n_sig_x = num_p + 1
            if lav['t_pausa_r'] > 0.05:
                t_rein_x = t_corte_ef + lav['t_pausa_r']
                print(f"  Pausa      : {0.0:.{dec_p}f} {res.unidad_prop}  (de {t_corte_ef:.0f} a {t_rein_x:.1f} min - descenso a Ce {ce_remi_extub:.1f} {ux_c})")
                print(f"  Infusion {n_sig_x} : {lav['tasa_r_extub']:.{dec_p}f} {res.unidad_prop}  (desde {t_rein_x:.1f} min en adelante - extubacion despierto)")
            else:
                print(f"  Infusion {n_sig_x} : {lav['tasa_r_extub']:.{dec_p}f} {res.unidad_prop}  (desde {t_corte_ef:.0f} min en adelante - extubacion despierto)")
        elif getattr(res.pk_prop, 'es_gas', False):
            if getattr(res.pk_prop, 'es_pbpk', False):
                print(f"  Educción   : Dial {dial_lavado_gas:.1f}% · FGF {fgf_lavado_gas:.1f} L/min  (desde {t_corte_ef:.0f} min en adelante - educción {fx.lower()})")
            else:
                print(f"  Educción   : {dial_lavado_gas:.1f} {_ux_s}  (desde {t_corte_ef:.0f} min en adelante - educción {fx.lower()})")
        else:
            print(f"  Detencion  : {0.0:.{dec_p}f} {_ux_s}  (desde {t_corte_ef:.0f} min en adelante - fin {fx.lower()})")

    if getattr(res.pk_remi, 'es_gas', False):
        if getattr(res.pk_remi, 'es_pbpk', False):
            _fgf_s_y = f"FGF ind={res.pk_remi.fgf_ind_lmin:.1f} -> mant={res.pk_remi.fgf_lmin:.1f} L/min" if abs(getattr(res.pk_remi, 'fgf_ind_lmin', res.pk_remi.fgf_lmin) - res.pk_remi.fgf_lmin) > 1e-6 else f"FGF={res.pk_remi.fgf_lmin:.1f} L/min"
            print(f"\n{fy.upper()} (Vaporizador PBPK | {_fgf_s_y}, FR={res.pk_remi.fr_rpm:.0f} rpm, VT={res.pk_remi.tv_ml:.0f} mL):")
            _pref_y, _uy_s = "Dial", "%"
        else:
            print(f"\n{fy.upper()} (Control etSEV%):")
            _pref_y, _uy_s = "Tramo", "% Vol (et)"
    else:
        print(f"\n{fy.upper()} (eventos de bomba en {res.unidad_remi}):")
        _pref_y, _uy_s = "Infusion", res.unidad_remi
    num_r = 0
    prev_br = 0.0
    for i, (a, b, r) in enumerate(inf_r_v, 1):
        if a > prev_br + 0.05:
            _fr0 = f"{prev_br:.1f}" if abs(prev_br - round(prev_br)) > 1e-3 else f"{prev_br:.0f}"
            _fr1 = f"{a:.1f}" if abs(a - round(a)) > 1e-3 else f"{a:.0f}"
            _p_gap_y = "Pausa      " if getattr(res.pk_remi, 'es_gas', False) else "Pausa      "
            print(f"  {_p_gap_y}: {0.0:.{dec_r}f} {_uy_s}  (de {_fr0} a {_fr1} min - pausa de bomba)")
        fmt_a = f"{a:.1f}" if abs(a - round(a)) > 1e-3 else f"{a:.0f}"
        fmt_b = f"{b:.1f}" if abs(b - round(b)) > 1e-3 else f"{b:.0f}"
        if r <= 1e-9:
            _p_lbl_y = "Pausa      " if getattr(res.pk_remi, 'es_gas', False) else "Pausa      "
            print(f"  {_p_lbl_y}: {0.0:.{dec_r}f} {_uy_s}  (de {fmt_a} a {fmt_b} min - pausa / descenso)")
        else:
            num_r += 1
            if tiene_desp:
                tramo = f"de {fmt_a} a {fmt_b} min"
            else:
                tramo = f"desde {fmt_a} min en adelante" if (i == len(inf_r_v) and b >= t_vista - 0.05) else f"de {fmt_a} a {fmt_b} min"
            print(f"  {_pref_y} {num_r} : {r:.{dec_r}f} {_uy_s}  ({tramo})")
        prev_br = max(prev_br, b)
    if (not tiene_desp) and inf_r_v and prev_br < t_vista - 0.05:
        _fcr0 = f"{prev_br:.1f}" if abs(prev_br - round(prev_br)) > 1e-3 else f"{prev_br:.0f}"
        print(f"  Corte      : {0.0:.{dec_r}f} {_uy_s}  (de {_fcr0} a {t_vista:.0f} min - bomba detenida)")
    if tiene_desp and lav is not None:
        if lav['es_extub'] and lav.get('titulado_eje') == 'y':
            n_sig = num_r + 1
            if lav['t_pausa_r'] > 0.05:
                t_rein = t_corte_ef + lav['t_pausa_r']
                print(f"  Pausa      : {0.0:.{dec_r}f} {res.unidad_remi}  (de {t_corte_ef:.0f} a {t_rein:.1f} min - descenso a Ce {ce_remi_extub:.1f} {uy_c})")
                print(f"  Infusion {n_sig} : {lav['tasa_r_extub']:.{dec_r}f} {res.unidad_remi}  (desde {t_rein:.1f} min en adelante - extubacion despierto)")
            else:
                print(f"  Infusion {n_sig} : {lav['tasa_r_extub']:.{dec_r}f} {res.unidad_remi}  (desde {t_corte_ef:.0f} min en adelante - extubacion despierto)")
        elif getattr(res.pk_remi, 'es_gas', False):
            if getattr(res.pk_remi, 'es_pbpk', False):
                print(f"  Educción   : Dial {dial_lavado_gas:.1f}% · FGF {fgf_lavado_gas:.1f} L/min  (desde {t_corte_ef:.0f} min en adelante - educción {fy.lower()})")
            else:
                print(f"  Educción   : {dial_lavado_gas:.1f} {_uy_s}  (desde {t_corte_ef:.0f} min en adelante - educción {fy.lower()})")
        else:
            print(f"  Detencion  : {0.0:.{dec_r}f} {res.unidad_remi}  (desde {t_corte_ef:.0f} min en adelante - fin {fy.lower()})")

# BLOQUE 3: MOTOR iTCI PARA TRIPLETES (3 FARMACOS — ISOSUPERFICIES 3D)
# Soporta ambos modos: iTCI Objetivo de Concentracion e iTCI Objetivo de Efecto
# ==============================================================================

class SuperficieTriple:
    """Superficie PD de 3 farmacos (X, Y, Z) con corte 2D en Z fijo e isosuperficie 3D."""

    def __init__(self, nombre: str, clave_multi: str, farmacos: Tuple[str, str, str],
                 es_indice: bool = False, decreciente: bool = False,
                 rango_obj: Tuple[float, float] = (50.0, 99.0),
                 default_ind: float = 95.0, default_mant: float = 80.0,
                 cx_min_seguro: float = 0.5, edad_ref: float = 40.0):
        self.nombre = nombre
        self.clave_multi = clave_multi
        self.farmacos = farmacos  # (fx, fy, fz)
        self.es_indice = bool(es_indice)
        self.decreciente = bool(decreciente)
        self.rango_obj = rango_obj
        self.default_ind = float(default_ind)
        self.default_mant = float(default_mant)
        self.cx_min_seguro = float(cx_min_seguro)
        self.edad_ref = float(edad_ref)

    def evaluar(self, cx, cy, cz, edad: Optional[float] = None):
        ed = self.edad_ref if edad is None else float(edad)
        return np.asarray(evaluar_interaccion_multi(self.clave_multi, cx, cy, ed, cz_fondo=cz), dtype=float)

    def resolver_x_en_corte(self, cy_vec: np.ndarray, cz_val: float, objetivo: float,
                            x_max: float = 12.0) -> np.ndarray:
        """Resuelve Ce_X(Ce_Y) para un valor fijo de Ce_Z = cz_val y efecto objetivo."""
        FM = FarmacoMatematica
        yv = np.asarray(cy_vec, dtype=float)
        zf = max(0.0, float(cz_val))
        tgt = float(objetivo)
        if not self.es_indice and tgt <= 1.0:
            tgt_p = np.clip(tgt, 0.01, 0.995)
        elif not self.es_indice:
            tgt_p = np.clip(tgt / 100.0, 0.01, 0.995)
        else:
            tgt_p = tgt

        # 1) Jeleazcov 2008 BIS (Propofol + Remifentanilo + Fentanilo)
        if 'Jeleazcov 2008' in self.clave_multi:
            bis_t = float(np.clip(tgt_p, 12.0, 92.0))
            c_req = ((94.0 - bis_t) / (bis_t - 9.8)) ** (1.0 / 1.27)
            cp = 4.8 * (c_req - (yv / 19.6) - (zf / 7.8))
            cp = np.where(cp >= 0.0, cp, np.nan)
            return cp

        # 2) Wang 2026 LMA (Propofol + Fentanilo + Sevoflurano)
        if 'Wang 2026' in self.clave_multi:
            out = np.full_like(yv, np.nan, dtype=float)
            for i, vf in enumerate(yv):
                v = float(FM.wang_2026_triple_iso_cprop(float(vf), zf, float(tgt_p)))
                if np.isfinite(v) and v >= 0.0:
                    out[i] = v
            return out

        # 3) Hannivoort 2016 PTOL / NSRI (Propofol + Remifentanilo + Sevoflurano)
        if 'Hannivoort 2016' in self.clave_multi:
            if 'NSRI' in self.clave_multi:
                # NSRI = 100 / (1 + (PTOL/(1-PTOL))^...) -> inversion numerica exacta sobre la curva 1D
                nsri_t = float(np.clip(tgt_p, 2.0, 98.0))
                out = np.full_like(yv, np.nan, dtype=float)
                for i, vr in enumerate(yv):
                    f0 = float(FM.hannivoort_2016_nsri(zf, 0.0, float(vr)))
                    if f0 <= nsri_t:
                        out[i] = 0.0
                        continue
                    fhi = float(FM.hannivoort_2016_nsri(zf, x_max, float(vr)))
                    if fhi > nsri_t:
                        continue
                    lo, hi = 0.0, x_max
                    for _ in range(28):
                        mid = 0.5 * (lo + hi)
                        if float(FM.hannivoort_2016_nsri(zf, mid, float(vr))) > nsri_t:
                            lo = mid
                        else:
                            hi = mid
                    out[i] = 0.5 * (lo + hi)
                return out
            else:
                cp = np.asarray(FM.hannivoort_2016_iso_cprop(zf, yv, float(tgt_p)), dtype=float)
                cp = np.where(np.isfinite(cp) & (cp >= 0.0), cp, np.nan)
                return cp

        return np.full_like(yv, np.nan, dtype=float)

    def resolver_corte_general(
        self, fondo_idx: int, c_fondo: float, bal_idx: int,
        v_bal: np.ndarray, objetivo: float, lim_solve: float = 12.0
    ) -> np.ndarray:
        """Resuelve Ce[solve_idx] en funcion de v_bal = Ce[bal_idx], fijando Ce[fondo_idx] = c_fondo."""
        solve_idx = 3 - int(fondo_idx) - int(bal_idx)
        bv = np.asarray(v_bal, dtype=float)
        tgt = float(objetivo)
        if not self.es_indice and tgt <= 1.0:
            tgt = tgt * 100.0

        def _eval_arr(s_arr):
            args = [None, None, None]
            args[fondo_idx] = np.full_like(bv, max(0.0, float(c_fondo)), dtype=float)
            args[bal_idx] = bv
            args[solve_idx] = s_arr
            return np.asarray(self.evaluar(args[0], args[1], args[2]), dtype=float)

        lo = np.zeros_like(bv, dtype=float)
        hi = np.full_like(bv, float(lim_solve), dtype=float)
        f_lo = _eval_arr(lo)
        f_hi = _eval_arr(hi)

        if self.decreciente:
            # Efecto baja al subir concentracion (ej. BIS / NSRI): f_lo >= f_hi
            already = f_lo <= tgt
            in_range = (f_lo >= tgt) & (f_hi <= tgt)
            for _ in range(26):
                mid = 0.5 * (lo + hi)
                fm = _eval_arr(mid)
                go_hi = fm > tgt
                lo = np.where(go_hi, mid, lo)
                hi = np.where(go_hi, hi, mid)
        else:
            # Efecto sube al subir concentracion (ej. Probabilidad %): f_lo <= f_hi
            already = f_lo >= tgt
            in_range = (f_lo <= tgt) & (f_hi >= tgt)
            for _ in range(26):
                mid = 0.5 * (lo + hi)
                fm = _eval_arr(mid)
                go_hi = fm < tgt
                lo = np.where(go_hi, mid, lo)
                hi = np.where(go_hi, hi, mid)

        res = np.where(in_range, 0.5 * (lo + hi), np.where(already, 0.0, np.nan))
        return res

    def resolver_z_superficie_3d(self, X_grid: np.ndarray, Y_grid: np.ndarray,
                                 objetivo: float, z_lim: float) -> np.ndarray:
        """Calcula la isosuperficie 3D Z(X, Y) para cualquier valor objetivo."""
        FM = FarmacoMatematica
        tgt = float(objetivo)
        if not self.es_indice and tgt <= 1.0:
            tgt_p = float(np.clip(tgt, 0.01, 0.995))
        elif not self.es_indice:
            tgt_p = float(np.clip(tgt / 100.0, 0.01, 0.995))
        else:
            tgt_p = tgt

        if 'Jeleazcov 2008' in self.clave_multi:
            bis_t = float(np.clip(tgt_p, 12.0, 92.0))
            c_req = ((94.0 - bis_t) / (bis_t - 9.8)) ** (1.0 / 1.27)
            zf = 7.8 * (c_req - (X_grid / 4.8) - (Y_grid / 19.6))
            zf = np.where((zf >= 0.0) & (zf <= z_lim), zf, np.nan)
            return zf

        if 'Wang 2026' in self.clave_multi:
            zf = np.asarray(FM.wang_2026_triple_iso_csevo(X_grid, Y_grid, tgt_p), dtype=float)
            zf = np.where(np.isfinite(zf) & (zf >= 0.0) & (zf <= z_lim), zf, np.nan)
            return zf

        if 'Hannivoort 2016' in self.clave_multi:
            if 'NSRI' in self.clave_multi:
                # Hallar PTOL equivalente a NSRI objetivo (relacion univoca via U)
                # En Hannivoort 2016: NSRI = 100 / (1 + (U/U50)^gamma) y PTOL = U^gamma / (1 + U^gamma)
                # Buscamos z en [0, z_lim] por biseccion vectorizada
                nsri_t = float(np.clip(tgt_p, 2.0, 98.0))
                lo = np.zeros_like(X_grid, dtype=float)
                hi = np.full_like(X_grid, float(z_lim), dtype=float)
                f_lo = np.asarray(FM.hannivoort_2016_nsri(lo, X_grid, Y_grid), dtype=float)
                f_hi = np.asarray(FM.hannivoort_2016_nsri(hi, X_grid, Y_grid), dtype=float)
                valid = (f_lo >= nsri_t) & (f_hi <= nsri_t)
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    f_m = np.asarray(FM.hannivoort_2016_nsri(mid, X_grid, Y_grid), dtype=float)
                    go_hi = f_m > nsri_t
                    lo = np.where(go_hi, mid, lo)
                    hi = np.where(go_hi, hi, mid)
                zf = np.where(valid, 0.5 * (lo + hi), np.nan)
                return zf
            else:
                zf = np.asarray(FM.hannivoort_2016_iso_csevo(X_grid, Y_grid, tgt_p), dtype=float)
                zf = np.where(np.isfinite(zf) & (zf >= 0.0) & (zf <= z_lim), zf, np.nan)
                return zf

        return np.full_like(X_grid, np.nan, dtype=float)


# Modelos de despertar para tripletes (reciben cx, cy, cz, edad)
MODELOS_DESPERTAR_TRIPLE: dict = {
    'Indice BIS (Jeleazcov 2008)':  lambda cx, cy, cz, edad=40.0: np.asarray(FarmacoMatematica.jeleazcov_2008_bis(cx, cy, cz), dtype=float),
    'Indice NSRI (Hannivoort 2016)': lambda cx, cy, cz, edad=40.0: np.asarray(FarmacoMatematica.hannivoort_2016_nsri(cz, cx, cy), dtype=float),
}

_SUP_TRIPLE_PRF_BIS = SuperficieTriple(
    'Indice BIS (Jeleazcov 2008)',
    'Triple: Propofol + Remifentanilo + Fentanilo — Indice BIS (Jeleazcov 2008)',
    ('Propofol', 'Remifentanilo', 'Fentanilo'),
    es_indice=True, decreciente=True, rango_obj=(25.0, 75.0),
    default_ind=45.0, default_mant=50.0, cx_min_seguro=1.0
)
_SUP_TRIPLE_PFS_WANG = SuperficieTriple(
    'Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    'Triple: Propofol + Fentanilo + Sevoflurano — Probabilidad de Tolerar la Colocacion de una ML (Wang 2026)',
    ('Propofol', 'Fentanilo', 'Sevoflurano'),
    es_indice=False, decreciente=False, rango_obj=(50.0, 99.0),
    default_ind=95.0, default_mant=85.0, cx_min_seguro=0.5
)
_SUP_TRIPLE_PRS_PTOL = SuperficieTriple(
    'Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)',
    'Triple: Propofol + Remifentanilo + Sevoflurano — Probabilidad de Tolerar la Laringoscopia (Hannivoort 2016)',
    ('Propofol', 'Remifentanilo', 'Sevoflurano'),
    es_indice=False, decreciente=False, rango_obj=(50.0, 99.0),
    default_ind=95.0, default_mant=80.0, cx_min_seguro=0.5
)
_SUP_TRIPLE_PRS_NSRI = SuperficieTriple(
    'Indice NSRI (Hannivoort 2016)',
    'Triple: Propofol + Remifentanilo + Sevoflurano — Indice NSRI (Hannivoort 2016)',
    ('Propofol', 'Remifentanilo', 'Sevoflurano'),
    es_indice=True, decreciente=True, rango_obj=(5.0, 80.0),
    default_ind=15.0, default_mant=35.0, cx_min_seguro=0.5
)

TRIPLETES_OBJETIVO: Dict[Tuple[str, str, str], dict] = {
    ('Propofol', 'Remifentanilo', 'Fentanilo'): {
        'label': 'Propofol + Remifentanilo + Fentanilo (IV + IV + IV)',
        'modelos': {
            _SUP_TRIPLE_PRF_BIS.nombre: _SUP_TRIPLE_PRF_BIS,
        },
        'default_ind': _SUP_TRIPLE_PRF_BIS.nombre,
        'default_mant': _SUP_TRIPLE_PRF_BIS.nombre,
        'modelos_desp': ['Indice BIS (Jeleazcov 2008)'],
        'default_desp': 'Indice BIS (Jeleazcov 2008)',
        'peeg_modo': 'PRF',
        'ce_x_def': (2.8, 2.0), 'ce_y_def': (4.0, 2.5), 'ce_z_def': (1.5, 1.0),
        'z_lim': 6.0, 'x_lim': 8.0, 'y_lim': 12.0,
        'y_range_iso': (0.5, 10.0),
    },
    ('Propofol', 'Fentanilo', 'Sevoflurano'): {
        'label': 'Propofol + Fentanilo + Sevoflurano (IV + IV + Gas PBPK)',
        'modelos': {
            _SUP_TRIPLE_PFS_WANG.nombre: _SUP_TRIPLE_PFS_WANG,
        },
        'default_ind': _SUP_TRIPLE_PFS_WANG.nombre,
        'default_mant': _SUP_TRIPLE_PFS_WANG.nombre,
        'modelos_desp': [],
        'default_desp': '',
        'peeg_modo': 'PFS',
        'ce_x_def': (2.5, 1.5), 'ce_y_def': (1.5, 1.0), 'ce_z_def': (0.8, 0.8),
        'z_lim': 3.5, 'x_lim': 8.0, 'y_lim': 3.5,
        'y_range_iso': (0.2, 3.0),
    },
    ('Propofol', 'Remifentanilo', 'Sevoflurano'): {
        'label': 'Propofol + Remifentanilo + Sevoflurano (IV + IV + Gas PBPK)',
        'modelos': {
            _SUP_TRIPLE_PRS_PTOL.nombre: _SUP_TRIPLE_PRS_PTOL,
            _SUP_TRIPLE_PRS_NSRI.nombre: _SUP_TRIPLE_PRS_NSRI,
        },
        'default_ind': _SUP_TRIPLE_PRS_PTOL.nombre,
        'default_mant': _SUP_TRIPLE_PRS_PTOL.nombre,
        'modelos_desp': ['Indice NSRI (Hannivoort 2016)'],
        'default_desp': 'Indice NSRI (Hannivoort 2016)',
        'peeg_modo': 'PRS',
        'ce_x_def': (2.5, 1.5), 'ce_y_def': (4.0, 2.5), 'ce_z_def': (0.8, 0.8),
        'z_lim': 3.5, 'x_lim': 8.0, 'y_lim': 12.0,
        'y_range_iso': (0.5, 10.0),
    },
}


@dataclass
class ConfigPlanTriple:
    farmaco_x: str = 'Propofol'
    farmaco_y: str = 'Remifentanilo'
    farmaco_z: str = 'Sevoflurano'
    modo_itci: str = 'efecto'           # 'efecto' | 'concentracion'
    p_target: float = 0.95              # 0.50..0.99 (prob) o valor directo (BIS/NSRI)
    t_llegada_min: float = 5.0
    pct_opioide: float = 55.0           # Balance en el corte fijo (modo efecto)
    ce_z_obj: float = 0.8               # Concentracion del farmaco de fondo Fase 1 (modo efecto)
    fondo_idx: int = 2                  # Indice del farmaco de fondo Fase 1 (0=X, 1=Y, 2=Z)
    bal_idx: int = 1                    # Indice del farmaco que se balancea Fase 1 (distinto de fondo_idx)
    # Modo concentracion (objetivos directos)
    ce_x_obj_manual: Optional[float] = None
    ce_y_obj_manual: Optional[float] = None
    ce_z_obj_manual: Optional[float] = None
    # Fase 2: Mantenimiento
    fase2_activa: bool = False
    t_fase2_min: float = 15.0
    t_llegada_f2_min: Optional[float] = None
    sup_fase2_nombre: str = ''
    p_target_fase2: float = 0.80
    pct_opioide_fase2: float = 55.0
    ce_z_obj2: float = 0.8
    fondo_idx2: int = 2                 # Indice del farmaco de fondo Fase 2
    bal_idx2: int = 1                   # Indice del farmaco que se balancea Fase 2
    ce_x_obj2_manual: Optional[float] = None
    ce_y_obj2_manual: Optional[float] = None
    ce_z_obj2_manual: Optional[float] = None
    relevo_dinamico: bool = False
    relevo_dinamico_f2: bool = False
    # Seguridad y bombas
    sobretiro_x: float = 40.0
    sobretiro_y: float = 40.0
    sobretiro_z: float = 40.0
    max_tasa_x: Optional[float] = None
    max_tasa_y: Optional[float] = None
    max_tasa_z: Optional[float] = None
    flujo_max_ml_h_x: float = 1200.0
    flujo_max_ml_h_y: float = 1200.0
    flujo_max_ml_h_z: float = 1200.0
    n_inf_x: int = 8
    n_inf_y: int = 8
    n_inf_z: int = 8
    unidad_x: Optional[str] = None
    unidad_y: Optional[str] = None
    unidad_z: Optional[str] = None


@dataclass
class ResultadoPlanTriple:
    farmaco_x: str
    farmaco_y: str
    farmaco_z: str
    pk_x: object
    pk_y: object
    pk_z: object
    ce_x_obj: float
    ce_y_obj: float
    ce_z_obj: float
    t: np.ndarray
    cp_x: np.ndarray
    ce_x: np.ndarray
    cp_y: np.ndarray
    ce_y: np.ndarray
    cp_z: np.ndarray
    ce_z: np.ndarray
    x_x: np.ndarray
    x_y: np.ndarray
    x_z: np.ndarray
    prob_efecto: np.ndarray
    inf_x_abs: list
    inf_x_clin: list
    inf_y_abs: list
    inf_y_clin: list
    inf_z_abs: list
    inf_z_clin: list
    sugeridos_corte: Dict[str, Tuple[float, float]]
    unidad_x: str
    unidad_y: str
    unidad_z: str
    modo_itci: str = 'efecto'
    p_efectivo_f1: float = 95.0
    p_efectivo_f2: Optional[float] = None
    fase2_activa: bool = False
    t_fase2_min: float = 15.0
    sup_fase2_nombre: str = ''
    p_target_fase2: float = 0.80
    ce_x_obj2: Optional[float] = None
    ce_y_obj2: Optional[float] = None
    ce_z_obj2: Optional[float] = None
    sugeridos_corte2: Optional[Dict[str, Tuple[float, float]]] = None
    fondo_idx: int = 2
    bal_idx: int = 1
    fondo_idx2: int = 2
    bal_idx2: int = 1
    relevo_meta_x: Optional[List[Tuple[float, float, float]]] = None
    relevo_meta_y: Optional[List[Tuple[float, float, float]]] = None


def _evaluar_peeg_nsri_triple(peeg_modo: Optional[str], cx: float, cy: float, cz: float, edad: float) -> Dict[str, float]:
    """Evalua los indices pEEG / NSRI proyectados en un punto 3D (Ce_X, Ce_Y, Ce_Z)."""
    if peeg_modo not in ('PRF', 'PFS', 'PRS'):
        return {}
    FM = FarmacoMatematica
    x, y, z, ed = float(cx), float(cy), float(cz), float(edad)

    def _s(v):
        return float(np.asarray(v, dtype=float).ravel()[0])

    if peeg_modo == 'PRF':
        return {
            'BIS (Jeleazcov 2008)': _s(FM.jeleazcov_2008_bis(x, y, z)),
        }
    if peeg_modo == 'PFS':
        return {}
    if peeg_modo == 'PRS':
        return {
            'NSRI (Hannivoort 2016)': _s(FM.hannivoort_2016_nsri(z, x, y)),
        }
    return {}


def obtener_corte_factible_triple(
    sup: SuperficieTriple,
    c_fondo: float,
    objetivo: float,
    lims_3: Tuple[float, float, float],
    fondo_idx: int = 2,
    bal_idx: int = 1
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[float, float]]]:
    """Obtiene la isobola factible (Ce[solve_idx], Ce[bal_idx]) fijando Ce[fondo_idx] = c_fondo."""
    f_i = int(fondo_idx)
    b_i = int(bal_idx) if int(bal_idx) != f_i else (1 if f_i != 1 else 0)
    s_i = 3 - f_i - b_i
    lim_b = float(lims_3[b_i])
    lim_s = float(lims_3[s_i])
    b_min = max(0.05, lim_b * 0.04)
    b_max = lim_b * 0.92
    b_grid = np.linspace(b_min, b_max, 180)
    s_iso = sup.resolver_corte_general(f_i, c_fondo, b_i, b_grid, objetivo, lim_solve=lim_s)

    s_min_seg = max(0.05, lim_s * 0.04)
    valid = np.isfinite(s_iso) & (s_iso >= s_min_seg) & (s_iso <= lim_s)
    if np.sum(valid) < 4:
        valid = np.isfinite(s_iso) & (s_iso >= 0.0) & (s_iso <= lim_s * 1.15)
    if np.sum(valid) < 2:
        b_f = np.linspace(b_min, b_max, 30)
        s_f = np.full_like(b_f, s_min_seg)
    else:
        b_f = b_grid[valid]
        s_f = np.maximum(0.05, s_iso[valid])

    def _pt(pct: float) -> Tuple[float, float]:
        idx = (np.clip(pct, 0.0, 100.0) / 100.0) * (len(b_f) - 1)
        i0 = int(np.floor(idx))
        i1 = min(len(b_f) - 1, i0 + 1)
        w = idx - i0
        return (float(s_f[i0] * (1 - w) + s_f[i1] * w), float(b_f[i0] * (1 - w) + b_f[i1] * w))

    sug = {
        'Conservador': _pt(20.0),
        'Equilibrado': _pt(55.0),
        'Despertar Optimo': _pt(95.0),
    }
    return s_f, b_f, sug


def _disenar_un_farmaco_triple(
    farmaco: str, pk, ce_obj1: float, ce_obj2: Optional[float],
    cfg: ConfigPlanTriple, dt: float,
    sobretiro: float, max_tasa: float, flujo_max: float,
    n_inf: int, unidad: str, dil_ug_ml: float, peso: float,
    objetivo_en_et_f1: bool = False, objetivo_en_et_f2: Optional[bool] = None
):
    """Disena infusiones (IV) o tramos (Gas PBPK) para 1 farmaco en Fase 1 y opcional Fase 2."""
    t_grid = np.arange(0.0, T_MAX_SIM_MIN + dt * 0.5, dt)
    es_gas = bool(getattr(pk, 'es_gas', False))
    if es_gas:
        pk.objetivo_en_et = bool(objetivo_en_et_f1)
        p1_abs, p1_clin = pk.disenar_tramos_causales(
            ce_obj=ce_obj1, t_llegada_min=cfg.t_llegada_min,
            max_pasos=n_inf, sobretiro_pct=sobretiro,
            val_max=float(max_tasa), t_max_global=T_MAX_SIM_MIN, dt=dt
        )
    else:
        fac_val, paso_val = _diseno_fac_paso_iv(farmaco, unidad, peso, dil_ug_ml)
        max_int = min(
            _tasa_max_interna_iv(farmaco, max_tasa, peso),
            _flujo_max_interno_iv(farmaco, flujo_max, dil_ug_ml)
        )
        p1_abs, _ = _disenar_infusiones_causales(
            pk=pk, ce_obj=ce_obj1, t_llegada_min=cfg.t_llegada_min,
            max_pasos=n_inf, sobretiro_cp_pct=sobretiro,
            max_tasa_abs_min=max_int,
            factor_tasa_clinica=fac_val, paso_tasa_clinica=paso_val,
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
        p1_clin = _convertir_perfs_a_unidad(p1_abs, farmaco, unidad, peso, dil_ug_ml)

    if cfg.fase2_activa and ce_obj2 is not None:
        t_f2 = float(cfg.t_fase2_min)
        t_lleg_f2 = float(cfg.t_llegada_f2_min) if getattr(cfg, 't_llegada_f2_min', None) is not None else float(cfg.t_llegada_min)
        t_pre = np.arange(0.0, t_f2 + dt * 0.5, dt)
        _, _, x_pre = pk.simular_con_estados(t_pre, p1_abs)
        x_ini = x_pre[-1]
        p1_cut_abs = filtrar_infusiones_hasta(p1_abs, t_f2)
        p1_cut_clin = filtrar_infusiones_hasta(p1_clin, t_f2)
        if es_gas:
            pk.objetivo_en_et = bool(objetivo_en_et_f1 if objetivo_en_et_f2 is None else objetivo_en_et_f2)
            p2_abs, p2_clin, _ = pk.disenar_tramos_fase2_causales(
                x_ini=x_ini, t_inicio=t_f2, ce_obj2=ce_obj2,
                t_llegada_min=t_lleg_f2, max_pasos=n_inf,
                sobretiro_pct=sobretiro, val_max=float(max_tasa),
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
        else:
            p2_abs, _, _ = _disenar_infusiones_fase2_causales(
                pk=pk, x_ini=x_ini, t_inicio=t_f2, ce_obj2=ce_obj2,
                t_llegada_min=t_lleg_f2, max_pasos=n_inf,
                sobretiro_cp_pct=sobretiro, max_tasa_abs_min=max_int,
                factor_tasa_clinica=fac_val, paso_tasa_clinica=paso_val,
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
            p2_clin = _convertir_perfs_a_unidad(p2_abs, farmaco, unidad, peso, dil_ug_ml)
        p_abs = p1_cut_abs + p2_abs
        p_clin = p1_cut_clin + p2_clin
    else:
        p_abs, p_clin = p1_abs, p1_clin

    cp, ce, x_st = pk.simular_con_estados(t_grid, p_abs)
    return cp, ce, x_st, p_abs, p_clin


def resolver_objetivo_triple(
    paciente: Paciente,
    sup_ind: SuperficieTriple,
    cfg: ConfigPlanTriple,
    dt: float = 0.1,
    pk_x_custom=None, pk_y_custom=None, pk_z_custom=None,
    dil_x_ug_ml: float = 10000.0, dil_y_ug_ml: float = 20.0, dil_z_ug_ml: float = 50.0
) -> ResultadoPlanTriple:
    """Resuelve el plan maestro causal 3-farmacos (0 a 1440 min) para ambos modos iTCI."""
    fx, fy, fz = cfg.farmaco_x, cfg.farmaco_y, cfg.farmaco_z
    t_cfg = TRIPLETES_OBJETIVO[(fx, fy, fz)]
    pk_x = pk_x_custom if pk_x_custom is not None else _crear_pk_fallback_iv(fx, paciente)
    pk_y = pk_y_custom if pk_y_custom is not None else _crear_pk_fallback_iv(fy, paciente)
    pk_z = pk_z_custom if pk_z_custom is not None else _crear_pk_fallback_iv(fz, paciente)
    sup_ind.edad_ref = float(paciente.edad)

    modo = str(cfg.modo_itci)
    if modo == 'concentracion':
        ce_x1 = max(0.01, float(cfg.ce_x_obj_manual if cfg.ce_x_obj_manual is not None else t_cfg['ce_x_def'][0]))
        ce_y1 = max(0.01, float(cfg.ce_y_obj_manual if cfg.ce_y_obj_manual is not None else t_cfg['ce_y_def'][0]))
        ce_z1 = max(0.0, float(cfg.ce_z_obj_manual if cfg.ce_z_obj_manual is not None else t_cfg['ce_z_def'][0]))
        p_eff1 = float(np.asarray(sup_ind.evaluar(ce_x1, ce_y1, ce_z1, paciente.edad), dtype=float).ravel()[0])
        sug1 = {}
    else:
        f_i1 = int(cfg.fondo_idx)
        b_i1 = int(cfg.bal_idx) if int(cfg.bal_idx) != f_i1 else (1 if f_i1 != 1 else 0)
        s_i1 = 3 - f_i1 - b_i1
        lims3 = (float(t_cfg['x_lim']), float(t_cfg['y_lim']), float(t_cfg['z_lim']))
        c_fnd1 = max(0.0, float(cfg.ce_z_obj))
        sf1, bf1, sug1 = obtener_corte_factible_triple(
            sup_ind, c_fnd1, cfg.p_target, lims3, fondo_idx=f_i1, bal_idx=b_i1
        )
        idx_f = (np.clip(cfg.pct_opioide, 0.0, 100.0) / 100.0) * (len(bf1) - 1)
        i0, i1 = int(np.floor(idx_f)), min(len(bf1) - 1, int(np.floor(idx_f)) + 1)
        w = idx_f - i0
        c_s1 = float(sf1[i0] * (1 - w) + sf1[i1] * w)
        c_b1 = float(bf1[i0] * (1 - w) + bf1[i1] * w)
        vec1 = [0.0, 0.0, 0.0]
        vec1[f_i1], vec1[b_i1], vec1[s_i1] = c_fnd1, c_b1, c_s1
        ce_x1, ce_y1, ce_z1 = vec1[0], vec1[1], vec1[2]
        p_eff1 = float(cfg.p_target if sup_ind.es_indice else cfg.p_target * 100.0)

    ce_x2 = ce_y2 = ce_z2 = None
    sug2 = None
    p_eff2 = None
    sup_f2 = t_cfg['modelos'].get(cfg.sup_fase2_nombre, sup_ind)
    sup_f2.edad_ref = float(paciente.edad)
    if cfg.fase2_activa:
        if modo == 'concentracion':
            ce_x2 = max(0.01, float(cfg.ce_x_obj2_manual if cfg.ce_x_obj2_manual is not None else t_cfg['ce_x_def'][1]))
            ce_y2 = max(0.01, float(cfg.ce_y_obj2_manual if cfg.ce_y_obj2_manual is not None else t_cfg['ce_y_def'][1]))
            ce_z2 = max(0.0, float(cfg.ce_z_obj2_manual if cfg.ce_z_obj2_manual is not None else t_cfg['ce_z_def'][1]))
            p_eff2 = float(np.asarray(sup_f2.evaluar(ce_x2, ce_y2, ce_z2, paciente.edad), dtype=float).ravel()[0])
            sug2 = {}
        else:
            f_i2 = int(cfg.fondo_idx2)
            b_i2 = int(cfg.bal_idx2) if int(cfg.bal_idx2) != f_i2 else (1 if f_i2 != 1 else 0)
            s_i2 = 3 - f_i2 - b_i2
            lims3 = (float(t_cfg['x_lim']), float(t_cfg['y_lim']), float(t_cfg['z_lim']))
            c_fnd2 = max(0.0, float(cfg.ce_z_obj2))
            sf2, bf2, sug2 = obtener_corte_factible_triple(
                sup_f2, c_fnd2, cfg.p_target_fase2, lims3, fondo_idx=f_i2, bal_idx=b_i2
            )
            idx_f2 = (np.clip(cfg.pct_opioide_fase2, 0.0, 100.0) / 100.0) * (len(bf2) - 1)
            j0, j1 = int(np.floor(idx_f2)), min(len(bf2) - 1, int(np.floor(idx_f2)) + 1)
            w2 = idx_f2 - j0
            c_s2 = float(sf2[j0] * (1 - w2) + sf2[j1] * w2)
            c_b2 = float(bf2[j0] * (1 - w2) + bf2[j1] * w2)
            vec2 = [0.0, 0.0, 0.0]
            vec2[f_i2], vec2[b_i2], vec2[s_i2] = c_fnd2, c_b2, c_s2
            ce_x2, ce_y2, ce_z2 = vec2[0], vec2[1], vec2[2]
            p_eff2 = float(cfg.p_target_fase2 if sup_f2.es_indice else cfg.p_target_fase2 * 100.0)

    _DEF_TASA = {'Propofol': 40.0, 'Remifentanilo': 2.0, 'Fentanilo': 10.0, 'Sevoflurano': 8.0}
    _DEF_UNI  = {'Propofol': 'mg/kg/h', 'Remifentanilo': 'ug/kg/min', 'Fentanilo': 'ug/kg/h', 'Sevoflurano': 'Dial (%) + FGF'}
    mt_x = float(cfg.max_tasa_x) if cfg.max_tasa_x is not None else _DEF_TASA.get(fx, 40.0)
    mt_y = float(cfg.max_tasa_y) if cfg.max_tasa_y is not None else _DEF_TASA.get(fy, 2.0)
    mt_z = float(cfg.max_tasa_z) if cfg.max_tasa_z is not None else _DEF_TASA.get(fz, 8.0)
    un_x = str(cfg.unidad_x) if cfg.unidad_x is not None else _DEF_UNI.get(fx, 'mg/kg/h')
    un_y = str(cfg.unidad_y) if cfg.unidad_y is not None else _DEF_UNI.get(fy, 'ug/kg/min')
    un_z = str(cfg.unidad_z) if cfg.unidad_z is not None else _DEF_UNI.get(fz, 'Dial (%) + FGF')

    cp_x, ce_x, x_x, inf_x_abs, inf_x_clin = _disenar_un_farmaco_triple(
        fx, pk_x, ce_x1, ce_x2, cfg, dt, cfg.sobretiro_x, mt_x,
        cfg.flujo_max_ml_h_x, cfg.n_inf_x, un_x, dil_x_ug_ml, paciente.peso
    )
    cp_y, ce_y, x_y, inf_y_abs, inf_y_clin = _disenar_un_farmaco_triple(
        fy, pk_y, ce_y1, ce_y2, cfg, dt, cfg.sobretiro_y, mt_y,
        cfg.flujo_max_ml_h_y, cfg.n_inf_y, un_y, dil_y_ug_ml, paciente.peso
    )
    usa_et_z1 = bool(getattr(pk_z, 'es_gas', False) and _modelo_usa_etsev(sup_ind.nombre))
    usa_et_z2 = bool(getattr(pk_z, 'es_gas', False) and _modelo_usa_etsev(sup_f2.nombre)) if cfg.fase2_activa else usa_et_z1
    cp_z, ce_z, x_z, inf_z_abs, inf_z_clin = _disenar_un_farmaco_triple(
        fz, pk_z, ce_z1, ce_z2, cfg, dt, cfg.sobretiro_z, mt_z,
        cfg.flujo_max_ml_h_z, cfg.n_inf_z, un_z, dil_z_ug_ml, paciente.peso,
        objetivo_en_et_f1=usa_et_z1, objetivo_en_et_f2=usa_et_z2
    )


    t_grid = np.arange(0.0, T_MAX_SIM_MIN + dt * 0.5, dt)
    sz_1 = cp_z if usa_et_z1 else ce_z
    p_ef = np.asarray(sup_ind.evaluar(ce_x, ce_y, sz_1, paciente.edad), dtype=float)

    # Optimizacion co-agente (iTCI sin bolos) en Tripletes: Fase 1 + Fase 2 (mantenimiento)
    relevo_meta_x: Optional[List[Tuple[float, float, float]]] = None
    relevo_meta_y: Optional[List[Tuple[float, float, float]]] = None
    _opt_f1_tri = bool(getattr(cfg, 'relevo_dinamico', False))
    _opt_f2_tri = bool(getattr(cfg, 'relevo_dinamico_f2', False))
    if (_opt_f1_tri or _opt_f2_tri) and str(getattr(cfg, 'modo_itci', 'efecto')) == 'efecto':
        i_ll = min(len(t_grid) - 1, max(1, int(round(cfg.t_llegada_min / dt))))
        es_ind_t = bool(getattr(sup_ind, 'es_indice', False))
        tgt_t = float(cfg.p_target) if es_ind_t else float(cfg.p_target) * 100.0
        p_ll = float(p_ef[i_ll])
        falta_t = (p_ll > tgt_t + 2.0) if es_ind_t else (p_ll < tgt_t - 2.0)

        f_noms = [fx, fy, fz]
        pks_t = [pk_x, pk_y, pk_z]
        comp_idx = s_i1 if (f_noms[s_i1] in ('Propofol', 'Remifentanilo') and not getattr(pks_t[s_i1], 'es_gas', False)) else 0
        c_lims = [float(t_cfg['x_lim']), float(t_cfg['y_lim']), float(t_cfg['z_lim'])]
        c_objs1 = [ce_x1, ce_y1, ce_z1]
        c_objs2 = [ce_x2, ce_y2, ce_z2]
        sz_2_ref = cp_z if usa_et_z2 else ce_z

        def _make_fn_comp_f2(c_idx: int):
            es_ind_f2 = bool(getattr(sup_f2, 'es_indice', False))
            tgt_f2 = float(cfg.p_target_fase2) if es_ind_f2 else float(cfg.p_target_fase2) * 100.0
            c_ss2 = float(c_objs2[c_idx])
            c_max2 = max(c_ss2 * 2.2, c_lims[c_idx] * 1.15)
            c_ser2 = [ce_x, ce_y, sz_2_ref]

            def _fn_f2(a, b, idx_b):
                t_ref = a + (0.65 if idx_b == 0 else 0.5) * (b - a)
                k_t = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                lo, hi = 0.0, float(c_max2)
                v_base = [float(c_ser2[0][k_t]), float(c_ser2[1][k_t]), float(c_ser2[2][k_t])]
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    v_base[c_idx] = mid
                    val = float(np.asarray(sup_f2.evaluar(v_base[0], v_base[1], v_base[2], paciente.edad), dtype=float).ravel()[0])
                    if es_ind_f2:
                        if val > tgt_f2:
                            lo = mid
                        else:
                            hi = mid
                    else:
                        if val < tgt_f2:
                            lo = mid
                        else:
                            hi = mid
                return float(np.clip(0.5 * (lo + hi), 0.5 * c_ss2, min(2.0 * c_ss2, c_max2)))
            return _fn_f2

        _usar_f1 = _opt_f1_tri and falta_t
        _usar_f2 = _opt_f2_tri and cfg.fase2_activa and (c_objs2[comp_idx] is not None)
        if _usar_f1 or _usar_f2:
            c_series = [ce_x, ce_y, sz_1]
            c_max_comp = max(c_objs1[comp_idx] * 2.4, c_lims[comp_idx] * 1.15)

            def _resolver_1d_tri(k_t: int) -> float:
                lo, hi = 0.0, float(c_max_comp)
                v_base = [float(c_series[0][k_t]), float(c_series[1][k_t]), float(c_series[2][k_t])]
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    v_base[comp_idx] = mid
                    val = float(np.asarray(sup_ind.evaluar(v_base[0], v_base[1], v_base[2], paciente.edad), dtype=float).ravel()[0])
                    if es_ind_t:
                        if val > tgt_t:
                            lo = mid
                        else:
                            hi = mid
                    else:
                        if val < tgt_t:
                            lo = mid
                        else:
                            hi = mid
                return float(np.clip(0.5 * (lo + hi), 0.5 * c_objs1[comp_idx], min(2.35 * c_objs1[comp_idx], c_max_comp)))

            def _fn_comp(a, b, idx_b):
                t_ref = b if idx_b == 0 else 0.5 * (a + b)
                k_t = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                return _resolver_1d_tri(k_t)

            if comp_idx == 0:
                fac_c, paso_c = _diseno_fac_paso_iv(fx, un_x, paciente.peso, dil_x_ug_ml)
                max_ic = min(_tasa_max_interna_iv(fx, mt_x, paciente.peso), _flujo_max_interno_iv(fx, cfg.flujo_max_ml_h_x, dil_x_ug_ml))
                if _usar_f1:
                    relevo_meta_x = []
                    p1_a, _ = _disenar_infusiones_relevo_causal(
                        pk=pk_x, ce_obj_fn=_fn_comp, ce_ss=ce_x1, t_llegada_min=cfg.t_llegada_min,
                        max_pasos=cfg.n_inf_x, sobretiro_cp_pct=cfg.sobretiro_x,
                        max_tasa_abs_min=max_ic, factor_tasa_clinica=fac_c, paso_tasa_clinica=paso_c,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, out_meta=relevo_meta_x
                    )
                    p1_c = _convertir_perfs_a_unidad(p1_a, fx, un_x, paciente.peso, dil_x_ug_ml)
                else:
                    p1_a, p1_c = inf_x_abs, inf_x_clin
                if cfg.fase2_activa and ce_x2 is not None:
                    t_f2 = float(cfg.t_fase2_min)
                    t_lleg_f2 = float(cfg.t_llegada_f2_min) if getattr(cfg, 't_llegada_f2_min', None) is not None else float(cfg.t_llegada_min)
                    t_pre = np.arange(0.0, t_f2 + dt * 0.5, dt)
                    p1_cut_a = filtrar_infusiones_hasta(p1_a, t_f2)
                    p1_cut_c = filtrar_infusiones_hasta(p1_c, t_f2)
                    _, _, x_pre = pk_x.simular_con_estados(t_pre, p1_cut_a)
                    p2_a, _, _ = _disenar_infusiones_fase2_causales(
                        pk=pk_x, x_ini=x_pre[-1], t_inicio=t_f2, ce_obj2=ce_x2,
                        t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_x,
                        sobretiro_cp_pct=cfg.sobretiro_x, max_tasa_abs_min=max_ic,
                        factor_tasa_clinica=fac_c, paso_tasa_clinica=paso_c,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=(_make_fn_comp_f2(0) if _usar_f2 else None)
                    )
                    p2_c = _convertir_perfs_a_unidad(p2_a, fx, un_x, paciente.peso, dil_x_ug_ml)
                    inf_x_abs = p1_cut_a + p2_a
                    inf_x_clin = p1_cut_c + p2_c
                else:
                    inf_x_abs, inf_x_clin = p1_a, p1_c
                cp_x, ce_x, x_x = pk_x.simular_con_estados(t_grid, inf_x_abs)
            elif comp_idx == 1:
                fac_c, paso_c = _diseno_fac_paso_iv(fy, un_y, paciente.peso, dil_y_ug_ml)
                max_ic = min(_tasa_max_interna_iv(fy, mt_y, paciente.peso), _flujo_max_interno_iv(fy, cfg.flujo_max_ml_h_y, dil_y_ug_ml))
                if _usar_f1:
                    relevo_meta_y = []
                    p1_a, _ = _disenar_infusiones_relevo_causal(
                        pk=pk_y, ce_obj_fn=_fn_comp, ce_ss=ce_y1, t_llegada_min=cfg.t_llegada_min,
                        max_pasos=cfg.n_inf_y, sobretiro_cp_pct=cfg.sobretiro_y,
                        max_tasa_abs_min=max_ic, factor_tasa_clinica=fac_c, paso_tasa_clinica=paso_c,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, out_meta=relevo_meta_y
                    )
                    p1_c = _convertir_perfs_a_unidad(p1_a, fy, un_y, paciente.peso, dil_y_ug_ml)
                else:
                    p1_a, p1_c = inf_y_abs, inf_y_clin
                if cfg.fase2_activa and ce_y2 is not None:
                    t_f2 = float(cfg.t_fase2_min)
                    t_lleg_f2 = float(cfg.t_llegada_f2_min) if getattr(cfg, 't_llegada_f2_min', None) is not None else float(cfg.t_llegada_min)
                    t_pre = np.arange(0.0, t_f2 + dt * 0.5, dt)
                    p1_cut_a = filtrar_infusiones_hasta(p1_a, t_f2)
                    p1_cut_c = filtrar_infusiones_hasta(p1_c, t_f2)
                    _, _, y_pre = pk_y.simular_con_estados(t_pre, p1_cut_a)
                    p2_a, _, _ = _disenar_infusiones_fase2_causales(
                        pk=pk_y, x_ini=y_pre[-1], t_inicio=t_f2, ce_obj2=ce_y2,
                        t_llegada_min=t_lleg_f2, max_pasos=cfg.n_inf_y,
                        sobretiro_cp_pct=cfg.sobretiro_y, max_tasa_abs_min=max_ic,
                        factor_tasa_clinica=fac_c, paso_tasa_clinica=paso_c,
                        t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=(_make_fn_comp_f2(1) if _usar_f2 else None)
                    )
                    p2_c = _convertir_perfs_a_unidad(p2_a, fy, un_y, paciente.peso, dil_y_ug_ml)
                    inf_y_abs = p1_cut_a + p2_a
                    inf_y_clin = p1_cut_c + p2_c
                else:
                    inf_y_abs, inf_y_clin = p1_a, p1_c
                cp_y, ce_y, x_y = pk_y.simular_con_estados(t_grid, inf_y_abs)

            p_ef = np.asarray(sup_ind.evaluar(ce_x, ce_y, sz_1, paciente.edad), dtype=float)

    if cfg.fase2_activa:
        m2 = t_grid >= cfg.t_fase2_min - 1e-6
        if np.any(m2):
            sz_2 = cp_z if usa_et_z2 else ce_z
            p_ef[m2] = np.asarray(sup_f2.evaluar(ce_x[m2], ce_y[m2], sz_2[m2], paciente.edad), dtype=float)

    return ResultadoPlanTriple(
        farmaco_x=fx, farmaco_y=fy, farmaco_z=fz,
        pk_x=pk_x, pk_y=pk_y, pk_z=pk_z,
        ce_x_obj=ce_x1, ce_y_obj=ce_y1, ce_z_obj=ce_z1,
        t=t_grid, cp_x=cp_x, ce_x=ce_x, cp_y=cp_y, ce_y=ce_y, cp_z=cp_z, ce_z=ce_z, x_x=x_x, x_y=x_y, x_z=x_z,
        prob_efecto=p_ef,
        inf_x_abs=inf_x_abs, inf_x_clin=inf_x_clin,
        inf_y_abs=inf_y_abs, inf_y_clin=inf_y_clin,
        inf_z_abs=inf_z_abs, inf_z_clin=inf_z_clin,
        sugeridos_corte=sug1,
        unidad_x=un_x, unidad_y=un_y, unidad_z=un_z,
        modo_itci=modo, p_efectivo_f1=p_eff1, p_efectivo_f2=p_eff2,
        fase2_activa=cfg.fase2_activa, t_fase2_min=cfg.t_fase2_min,
        sup_fase2_nombre=sup_f2.nombre, p_target_fase2=cfg.p_target_fase2,
        ce_x_obj2=ce_x2, ce_y_obj2=ce_y2, ce_z_obj2=ce_z2,
        sugeridos_corte2=sug2,
        fondo_idx=int(cfg.fondo_idx), bal_idx=int(cfg.bal_idx),
        fondo_idx2=int(cfg.fondo_idx2), bal_idx2=int(cfg.bal_idx2),
        relevo_meta_x=relevo_meta_x, relevo_meta_y=relevo_meta_y
    )


def calcular_despertar_triple(
    paciente: Paciente, sup_ind: SuperficieTriple, res: ResultadoPlanTriple,
    t_corte: float, modelo_despertar: str, dur_lavado: float = 40.0, dt: float = 0.1,
    dial_lavado_gas: float = 0.0, fgf_lavado_gas: float = 12.0, bis_umbral_desp: float = 80.0
) -> dict:
    """Simula educcion de los 3 farmacos a partir de t_corte."""
    dt_r = float(res.t[1] - res.t[0])
    idx = int(np.clip(round(t_corte / dt_r), 0, len(res.t) - 1))

    def _lavar_uno(pk, x_arr):
        if getattr(pk, 'es_gas', False):
            return pk.simular_lavado(x_arr[idx], duracion_min=dur_lavado, dt=dt_r,
                                     dial_lavado=dial_lavado_gas, fgf_lavado=fgf_lavado_gas)
        return pk.simular_lavado(x_arr[idx], duracion_min=dur_lavado, dt=dt_r)

    t_rel, cp_x, ce_x = _lavar_uno(res.pk_x, res.x_x)
    in_x = getattr(res.pk_x, '_last_lavado_in', None)
    _, cp_y, ce_y = _lavar_uno(res.pk_y, res.x_y)
    in_y = getattr(res.pk_y, '_last_lavado_in', None)
    _, cp_z, ce_z = _lavar_uno(res.pk_z, res.x_z)
    in_z = getattr(res.pk_z, '_last_lavado_in', None)

    t_cfg = TRIPLETES_OBJETIVO[(res.farmaco_x, res.farmaco_y, res.farmaco_z)]
    sup_ef = t_cfg['modelos'].get(res.sup_fase2_nombre, sup_ind) if (res.fase2_activa and t_corte >= res.t_fase2_min - 1e-6) else sup_ind
    p_ef = np.asarray(sup_ef.evaluar(ce_x, ce_y, ce_z, paciente.edad), dtype=float)
    fn_d = MODELOS_DESPERTAR_TRIPLE[modelo_despertar]
    p_ror = np.asarray(fn_d(ce_x, ce_y, ce_z, paciente.edad), dtype=float)

    es_bis_umbral = ('BIS' in str(modelo_despertar) or 'NSRI' in str(modelo_despertar))
    umbral_tag = 'BIS' if 'BIS' in str(modelo_despertar) else 'NSRI'
    umbral_op = '>='
    if es_bis_umbral:
        idx_b = np.where(p_ror >= float(bis_umbral_desp))[0]
        i_b = int(idx_b[0]) if len(idx_b) > 0 else None
        return {
            't_abs': t_corte + t_rel, 't_rel': t_rel,
            'cp_x': cp_x, 'ce_x': ce_x, 'cp_y': cp_y, 'ce_y': ce_y, 'cp_z': cp_z, 'ce_z': ce_z, 'in_x': in_x, 'in_y': in_y, 'in_z': in_z,
            'p_ef': p_ef, 'p_ror': p_ror, 'modelo': modelo_despertar,
            'es_bis_umbral': True, 'bis_umbral': float(bis_umbral_desp), 'umbral_tag': umbral_tag, 'umbral_op': umbral_op,
            't_desp_bis': float(t_rel[i_b]) if i_b is not None else None, 'idx_bis': i_b,
            't_desp_50': None, 't_desp_80': None, 'idx_50': None, 'idx_80': None,
        }
    idx50 = np.where(p_ror >= 50.0)[0]
    idx80 = np.where(p_ror >= 80.0)[0]
    i50 = int(idx50[0]) if len(idx50) > 0 else None
    i80 = int(idx80[0]) if len(idx80) > 0 else None
    return {
        't_abs': t_corte + t_rel, 't_rel': t_rel,
        'cp_x': cp_x, 'ce_x': ce_x, 'cp_y': cp_y, 'ce_y': ce_y, 'cp_z': cp_z, 'ce_z': ce_z, 'in_x': in_x, 'in_y': in_y, 'in_z': in_z,
        'p_ef': p_ef, 'p_ror': p_ror, 'modelo': modelo_despertar,
        'es_bis_umbral': False, 'bis_umbral': float(bis_umbral_desp), 'umbral_tag': umbral_tag,
        't_desp_bis': None, 'idx_bis': None,
        't_desp_50': float(t_rel[i50]) if i50 is not None else None,
        't_desp_80': float(t_rel[i80]) if i80 is not None else None,
        'idx_50': i50, 'idx_80': i80,
    }


def _puntos_clave_peeg_triple(peeg_modo, sup_ind, cfg, res, t_v, ce_x, ce_y, ce_z, p_ef, lav, edad):
    """Calcula diccionarios pEEG/NSRI en Pico Induccion, Mantenimiento, Desp 50% y Desp 80%."""
    if peeg_modo not in ('PRF', 'PFS', 'PRS') or len(t_v) == 0:
        return {}, {}, {}, {}, 0, (0.0, 0.0, 0.0)
    decr = bool(sup_ind.decreciente)
    m_ind = (t_v <= res.t_fase2_min + 1e-6) if (res.fase2_activa and res.t_fase2_min > 0) else np.ones_like(t_v, dtype=bool)
    pool = np.where(m_ind)[0]
    i_pk = int(pool[int(np.argmin(p_ef[pool]) if decr else np.argmax(p_ef[pool]))]) if len(pool) > 0 else int(np.argmin(p_ef) if decr else np.argmax(p_ef))
    d_pk = _evaluar_peeg_nsri_triple(peeg_modo, ce_x[i_pk], ce_y[i_pk], ce_z[i_pk], edad)

    if res.fase2_activa and res.ce_x_obj2 is not None:
        m_est = t_v >= (res.t_fase2_min + max(float(cfg.t_llegada_f2_min) if getattr(cfg, 't_llegada_f2_min', None) is not None else float(cfg.t_llegada_min), 3.0))
        if np.any(m_est):
            cx_m, cy_m, cz_m = float(np.mean(ce_x[m_est])), float(np.mean(ce_y[m_est])), float(np.mean(ce_z[m_est]))
        else:
            cx_m, cy_m, cz_m = float(res.ce_x_obj2), float(res.ce_y_obj2), float(res.ce_z_obj2)
    else:
        m_est = t_v >= max(cfg.t_llegada_min + 1.0, 6.0)
        if np.any(m_est):
            cx_m, cy_m, cz_m = float(np.mean(ce_x[m_est])), float(np.mean(ce_y[m_est])), float(np.mean(ce_z[m_est]))
        else:
            cx_m, cy_m, cz_m = float(res.ce_x_obj), float(res.ce_y_obj), float(res.ce_z_obj)
    d_mant = _evaluar_peeg_nsri_triple(peeg_modo, cx_m, cy_m, cz_m, edad)

    if lav is not None and lav.get('es_bis_umbral'):
        ib = lav.get('idx_bis')
        d_50 = (_evaluar_peeg_nsri_triple(peeg_modo, lav['ce_x'][ib], lav['ce_y'][ib], lav['ce_z'][ib], edad)
                if ib is not None else {})
        d_80 = {}
    else:
        d_50 = (_evaluar_peeg_nsri_triple(peeg_modo, lav['ce_x'][lav['idx_50']], lav['ce_y'][lav['idx_50']], lav['ce_z'][lav['idx_50']], edad)
                if (lav is not None and lav.get('idx_50') is not None) else {})
        d_80 = (_evaluar_peeg_nsri_triple(peeg_modo, lav['ce_x'][lav['idx_80']], lav['ce_y'][lav['idx_80']], lav['ce_z'][lav['idx_80']], edad)
                if (lav is not None and lav.get('idx_80') is not None) else {})
    return d_pk, d_mant, d_50, d_80, i_pk, (cx_m, cy_m, cz_m)


def imprimir_esquema_triple(
    paciente: Paciente, sup_ind: SuperficieTriple, cfg: ConfigPlanTriple, res: ResultadoPlanTriple,
    t_vista: float = 45.0, simular_despertar: bool = False, t_corte: Optional[float] = None,
    modelo_despertar: Optional[str] = None, dial_lavado_gas: float = 0.0, fgf_lavado_gas: float = 12.0,
    bis_umbral_desp: float = 80.0
) -> None:
    fx, fy, fz = res.farmaco_x, res.farmaco_y, res.farmaco_z
    mx, my, mz = META_IV_OBJ[fx], META_IV_OBJ[fy], META_IV_OBJ[fz]
    ux_c, uy_c, uz_c = str(mx['conc_u']), str(my['conc_u']), str(mz['conc_u'])
    t_cfg = TRIPLETES_OBJETIVO[(fx, fy, fz)]
    peeg_modo = t_cfg.get('peeg_modo', None)
    es_ind = bool(sup_ind.es_indice)
    es_conc = (res.modo_itci == 'concentracion')
    mod_d = modelo_despertar if (modelo_despertar in MODELOS_DESPERTAR_TRIPLE) else t_cfg['default_desp']
    simular_despertar = bool(simular_despertar and len(t_cfg.get('modelos_desp', [])) > 0 and mod_d in MODELOS_DESPERTAR_TRIPLE)

    t_corte_ef = float(t_corte) if (simular_despertar and t_corte is not None) else t_vista
    t_act_fin = min(t_vista, t_corte_ef) if simular_despertar else t_vista
    mask = res.t <= t_act_fin + 1e-6
    t_v = res.t[mask]
    ce_x, ce_y, ce_z = res.ce_x[mask], res.ce_y[mask], res.ce_z[mask]
    p_ef = res.prob_efecto[mask]

    dur_lav = max(40.0, t_vista - t_corte_ef)
    lav = (calcular_despertar_triple(
        paciente, sup_ind, res, t_corte_ef, mod_d, dur_lavado=dur_lav,
        dial_lavado_gas=dial_lavado_gas, fgf_lavado_gas=fgf_lavado_gas, bis_umbral_desp=bis_umbral_desp
    ) if simular_despertar else None)

    meta_u = 'BIS' if 'BIS' in sup_ind.nombre else ('NSRI' if 'NSRI' in sup_ind.nombre else '')
    m1_s = f"{meta_u} {res.p_efectivo_f1:.1f}" if es_ind else f"{res.p_efectivo_f1:.1f}%"
    m2_s = (f"{meta_u} {res.p_efectivo_f2:.1f}" if es_ind else f"{res.p_efectivo_f2:.1f}%") if res.p_efectivo_f2 is not None else m1_s

    print("=" * 94)
    print(f"ESQUEMA CAUSAL iTCI TRIPLE ({'OBJETIVO DE CONCENTRACION' if es_conc else 'OBJETIVO DE EFECTO'}) | Horizonte: {t_vista:.0f} min")
    print("=" * 94)
    _rel_tag = ' | Optimizacion co-agente: ACTIVA' if (bool(getattr(cfg, 'relevo_dinamico', False)) and str(getattr(cfg, 'modo_itci', 'efecto')) == 'efecto') else ''
    print(f"Triplete     : {fx} + {fy} + {fz} | Modelo: {sup_ind.nombre}{_rel_tag}")
    _vz = 'etSEV' if (getattr(res.pk_z, 'es_gas', False) and _modelo_usa_etsev(sup_ind.nombre)) else 'Ce'
    print(f"Induccion    : Ce {fx} = {res.ce_x_obj:.2f} {ux_c} | Ce {fy} = {res.ce_y_obj:.2f} {uy_c} | {_vz} {fz} = {res.ce_z_obj:.2f} {uz_c} -> {m1_s}")
    if res.fase2_activa and res.ce_x_obj2 is not None:
        print(f"Mant. Fase 2 : desde t={res.t_fase2_min:.0f} min | Ce {fx} = {res.ce_x_obj2:.2f} | Ce {fy} = {res.ce_y_obj2:.2f} | {_vz} {fz} = {res.ce_z_obj2:.2f} -> {m2_s}")
    if lav is not None:
        if lav.get('es_bis_umbral'):
            bu = float(lav['bis_umbral'])
            sb = f"+{lav['t_desp_bis']:.1f} min (t={t_corte_ef + lav['t_desp_bis']:.1f}m)" if lav['t_desp_bis'] is not None else f">{dur_lav:.0f} min"
            print(f"Educcion     : Corte t={t_corte_ef:.0f} min | {mod_d} | Cruce {lav.get('umbral_tag', 'BIS')}{lav.get('umbral_op', '>=')}{bu:.0f}: {sb}")
        else:
            s50 = f"+{lav['t_desp_50']:.1f} min (t={t_corte_ef + lav['t_desp_50']:.1f}m)" if lav['t_desp_50'] is not None else f">{dur_lav:.0f} min"
            s80 = f"+{lav['t_desp_80']:.1f} min (t={t_corte_ef + lav['t_desp_80']:.1f}m)" if lav['t_desp_80'] is not None else f">{dur_lav:.0f} min"
            print(f"Educcion     : Corte t={t_corte_ef:.0f} min | {mod_d} | Desp. 50%: {s50} | Desp. 80%: {s80}")

    if peeg_modo in ('PRF', 'PRS') and len(t_v) > 0:
        d_pk, d_mant, d_50, d_80, i_pk, (cx_m, cy_m, cz_m) = _puntos_clave_peeg_triple(
            peeg_modo, sup_ind, cfg, res, t_v, ce_x, ce_y, ce_z, p_ef, lav, paciente.edad
        )
        if d_pk:
            _fmt = lambda d: " | ".join(f"{k} {v:.1f}" for k, v in d.items())
            ef_pk = f"{meta_u} {p_ef[i_pk]:.1f}" if es_ind else f"P={p_ef[i_pk]:.1f}%"
            print("Indice 3F    :")
            print(f"  Pico Inducc. (t={t_v[i_pk]:.1f}m, {ef_pk}, Ce={ce_x[i_pk]:.2f}/{ce_y[i_pk]:.2f}/{ce_z[i_pk]:.2f}): {_fmt(d_pk)}")
            print(f"  Mantenimiento (Ce={cx_m:.2f}/{cy_m:.2f}/{cz_m:.2f}): {_fmt(d_mant)}")
            if lav is not None and lav.get('es_bis_umbral') and d_50 and lav['idx_bis'] is not None:
                ib = lav['idx_bis']
                print(f"  Desp. 3F     ({lav.get('umbral_tag', 'BIS')}{lav.get('umbral_op', '>=')}{lav['bis_umbral']:.0f}, t={t_corte_ef + lav['t_desp_bis']:.1f}m, +{lav['t_desp_bis']:.1f}m, Ce={lav['ce_x'][ib]:.2f}/{lav['ce_y'][ib]:.2f}/{lav['ce_z'][ib]:.2f}): {_fmt(d_50)}")

    def _print_farmaco(fname, pk, inf_clin, unidad):
        pasos = filtrar_infusiones_hasta(inf_clin, t_act_fin)
        if getattr(pk, 'es_gas', False):
            if getattr(pk, 'es_pbpk', False):
                _fgf_s = f"FGF ind={pk.fgf_ind_lmin:.1f} -> mant={pk.fgf_lmin:.1f} L/min" if abs(getattr(pk, 'fgf_ind_lmin', pk.fgf_lmin) - pk.fgf_lmin) > 1e-6 else f"FGF={pk.fgf_lmin:.1f} L/min"
                print(f"\n{fname.upper()} (Vaporizador PBPK | {_fgf_s}, FR={pk.fr_rpm:.0f} rpm, VT={pk.tv_ml:.0f} mL):")
                pref, u_s = "Dial", "%"
            else:
                print(f"\n{fname.upper()} (Control etSEV%):")
                pref, u_s = "Tramo", "% Vol (et)"
        else:
            print(f"\n{fname.upper()} (eventos de bomba en {unidad}):")
            pref, u_s = "Infusion", unidad
        es_dial_pbpk = bool(getattr(pk, 'es_gas', False) and getattr(pk, 'es_pbpk', False))
        dec_u = 1 if getattr(pk, 'es_gas', False) else _factor_unidad_iv(fname, unidad, 70.0, 1000.0)[2]
        r0_fmt = f"{0.0:5.1f}" if es_dial_pbpk else f"{0.0:7.{dec_u}f}"
        prev_t1 = 0.0
        n_act = 0
        for t0, t1, r in pasos:
            if t0 > prev_t1 + 0.05:
                print(f"  Pausa     : {prev_t1:6.1f} -> {t0:6.1f} min  (dur {t0 - prev_t1:5.1f} min) : {r0_fmt} {u_s}")
            if r <= 1e-9:
                print(f"  Pausa     : {t0:6.1f} -> {t1:6.1f} min  (dur {t1 - t0:5.1f} min) : {r0_fmt} {u_s}")
            else:
                n_act += 1
                r_str = f"{r:5.1f}" if es_dial_pbpk else f"{r:7.{dec_u}f}"
                print(f"  {pref} {n_act:2d}: {t0:6.1f} -> {t1:6.1f} min  (dur {t1 - t0:5.1f} min) : {r_str} {u_s}")
            prev_t1 = max(prev_t1, t1)
        if simular_despertar and t_corte_ef < t_vista - 1e-6:
            if es_dial_pbpk:
                print(f"  Educción  : {t_corte_ef:6.1f} -> {t_vista:6.1f} min : Dial {dial_lavado_gas:.1f}% | FGF {fgf_lavado_gas:.1f} L/min")
            else:
                print(f"  Corte     : {t_corte_ef:6.1f} -> {t_vista:6.1f} min : {r0_fmt} {u_s}")
        elif pasos and prev_t1 < t_vista - 0.05:
            if es_dial_pbpk:
                print(f"  Corte     : {prev_t1:6.1f} -> {t_vista:6.1f} min : Dial   0.0% | FGF {fgf_lavado_gas:.1f} L/min")
            else:
                print(f"  Corte     : {prev_t1:6.1f} -> {t_vista:6.1f} min : {r0_fmt} {u_s}")

    _print_farmaco(fx, res.pk_x, res.inf_x_clin, res.unidad_x)
    _print_farmaco(fy, res.pk_y, res.inf_y_clin, res.unidad_y)
    _print_farmaco(fz, res.pk_z, res.inf_z_clin, res.unidad_z)

def _parametros_tasa_iv(farmaco: str, unidad: str, peso: float, dil_ug_ml: float,
                        max_tasa_slider: float, flujo_max_ml_h: float) -> Tuple[float, float, float]:
    f_dis, p_dis = _diseno_fac_paso_iv(farmaco, unidad, peso, dil_ug_ml)
    max_abs = min(
        _tasa_max_interna_iv(farmaco, max_tasa_slider, peso),
        _flujo_max_interno_iv(farmaco, flujo_max_ml_h, dil_ug_ml)
    )
    return float(f_dis), float(p_dis), float(max_abs)


def _replanificar_itci_dinamico_2f(
    res: ResultadoPlan,
    pac: Paciente,
    sup_new,
    t_ef: float,
    modo_itci: str,
    p_target_new: float,
    pct_op_new: float,
    ce_x_man: float,
    ce_y_man: float,
    t_trans_min: float,
    relevo_dinamico: bool,
    cx_cfg: dict,
    cy_cfg: dict,
    dt: float = 0.1,
    preservar_fase2: bool = False,
    mantener_efecto_transicion: bool = False,
) -> Tuple[ResultadoPlan, float, float, float]:
    """Congela [0, t_ef] y replanifica causalmente [t_ef -> 1440] desde el estado real en t_ef (2F)."""
    fx, fy = res.farmaco_x, res.farmaco_y
    pk_p, pk_r = res.pk_prop, res.pk_remi
    t_grid = res.t
    idx_ef = int(np.clip(round(t_ef / dt), 1, len(t_grid) - 2))
    t_ef_exact = float(t_grid[idx_ef])

    p_past_clin = filtrar_infusiones_hasta(res.inf_prop_clin, t_ef_exact)
    r_past_clin = filtrar_infusiones_hasta(res.inf_remi_clin, t_ef_exact)

    x_p_ini = res.x_prop[idx_ef].copy()
    x_r_ini = res.x_remi[idx_ef].copy()

    sup_new.edad_ref = float(pac.edad)
    usa_et = _modelo_usa_etsev(sup_new.nombre)
    es_ind = bool(getattr(sup_new, 'es_indice', False))

    if modo_itci == 'concentracion':
        ce_p_new = max(0.0, float(ce_x_man))
        ce_r_new = max(0.0, float(ce_y_man))
        p_ef_new = float(np.asarray(sup_new.probabilidad(ce_p_new, ce_r_new), dtype=float).ravel()[0])
    else:
        cfg_tmp = ConfigPlan(
            p_target=p_target_new, t_llegada_min=t_trans_min, pct_opioide=pct_op_new,
            max_tasa_prop_mg_kg_h=float(cx_cfg['max_tasa']),
            max_tasa_remi_ug_kg_min=float(cy_cfg['max_tasa']),
            farmaco_x=fx, farmaco_y=fy
        )
        cp_iso, cr_iso, _ = obtener_isobola_factible(
            pac, sup_new, cfg_tmp, pk_prop_custom=pk_p, pk_remi_custom=pk_r
        )
        idx_f = (np.clip(pct_op_new, 0.0, 100.0) / 100.0) * (len(cr_iso) - 1)
        j0 = int(np.floor(idx_f))
        j1 = min(len(cr_iso) - 1, j0 + 1)
        w2 = idx_f - j0
        ce_p_new = float(cp_iso[j0] * (1.0 - w2) + cp_iso[j1] * w2)
        ce_r_new = float(cr_iso[j0] * (1.0 - w2) + cr_iso[j1] * w2)
        p_ef_new = float(p_target_new if es_ind else p_target_new * 100.0)

    _dil_p_dyn = float(getattr(res, 'dil_prop_ug_ml', cx_cfg['dil']))
    _dil_r_dyn = float(getattr(res, 'dil_remi_ug_ml', cy_cfg['dil']))
    fp_clin, pp_clin, max_p_abs = _parametros_tasa_iv(
        fx, cx_cfg['unidad'], pac.peso, _dil_p_dyn,
        float(cx_cfg['max_tasa']), float(cx_cfg.get('flujo_max', 1200.0))
    )
    fr_clin, pr_clin, max_r_abs = _parametros_tasa_iv(
        fy, cy_cfg['unidad'], pac.peso, _dil_r_dyn,
        float(cy_cfg['max_tasa']), float(cy_cfg.get('flujo_max', 1200.0))
    )
    _fp_disp_past, _, _ = _factor_unidad_iv(fx, getattr(res, 'unidad_prop', cx_cfg['unidad']), pac.peso, _dil_p_dyn)
    _fr_disp_past, _, _ = _factor_unidad_iv(fy, getattr(res, 'unidad_remi', cy_cfg['unidad']), pac.peso, _dil_r_dyn)
    p_past_abs = (list(p_past_clin) if getattr(pk_p, 'es_gas', False)
                  else [(a, b, r / max(_fp_disp_past, 1e-12)) for (a, b, r) in p_past_clin])
    r_past_abs = (list(r_past_clin) if getattr(pk_r, 'es_gas', False)
                  else [(a, b, r / max(_fr_disp_past, 1e-12)) for (a, b, r) in r_past_clin])

    if ce_p_new <= 1e-6:
        p_fut_abs = [(t_ef_exact, T_MAX_SIM_MIN, 0.0)]
        p_fut_clin = [(t_ef_exact, T_MAX_SIM_MIN, 0.0)]
    elif getattr(pk_p, 'es_gas', False):
        pk_p.objetivo_en_et = usa_et
        p_fut_abs, p_fut_clin, _ = pk_p.disenar_tramos_fase2_causales(
            x_ini=x_p_ini, t_inicio=t_ef_exact, ce_obj2=ce_p_new,
            t_llegada_min=t_trans_min, max_pasos=int(cx_cfg['n_inf']),
            sobretiro_pct=float(cx_cfg['sobretiro']), val_max=float(cx_cfg['max_tasa']),
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
    else:
        p_fut_abs, _, _ = _disenar_infusiones_fase2_causales(
            pk=pk_p, x_ini=x_p_ini, t_inicio=t_ef_exact, ce_obj2=ce_p_new,
            t_llegada_min=t_trans_min, max_pasos=int(cx_cfg['n_inf']),
            sobretiro_cp_pct=float(cx_cfg['sobretiro']), max_tasa_abs_min=max_p_abs,
            factor_tasa_clinica=fp_clin, paso_tasa_clinica=pp_clin,
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
        p_fut_clin = _convertir_perfs_a_unidad(p_fut_abs, fx, cx_cfg['unidad'], pac.peso, _dil_p_dyn)

    if ce_r_new <= 1e-6:
        r_fut_abs = [(t_ef_exact, T_MAX_SIM_MIN, 0.0)]
        r_fut_clin = [(t_ef_exact, T_MAX_SIM_MIN, 0.0)]
    elif getattr(pk_r, 'es_gas', False):
        pk_r.objetivo_en_et = usa_et
        r_fut_abs, r_fut_clin, _ = pk_r.disenar_tramos_fase2_causales(
            x_ini=x_r_ini, t_inicio=t_ef_exact, ce_obj2=ce_r_new,
            t_llegada_min=t_trans_min, max_pasos=int(cy_cfg['n_inf']),
            sobretiro_pct=float(cy_cfg['sobretiro']), val_max=float(cy_cfg['max_tasa']),
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
    else:
        r_fut_abs, _, _ = _disenar_infusiones_fase2_causales(
            pk=pk_r, x_ini=x_r_ini, t_inicio=t_ef_exact, ce_obj2=ce_r_new,
            t_llegada_min=t_trans_min, max_pasos=int(cy_cfg['n_inf']),
            sobretiro_cp_pct=float(cy_cfg['sobretiro']), max_tasa_abs_min=max_r_abs,
            factor_tasa_clinica=fr_clin, paso_tasa_clinica=pr_clin,
            t_max_global=T_MAX_SIM_MIN, dt=dt
        )
        r_fut_clin = _convertir_perfs_a_unidad(r_fut_abs, fy, cy_cfg['unidad'], pac.peso, _dil_r_dyn)

    all_p_abs = p_past_abs + p_fut_abs
    all_p_clin = p_past_clin + p_fut_clin
    all_r_abs = r_past_abs + r_fut_abs
    all_r_clin = r_past_clin + r_fut_clin

    cp_p, ce_p, x_p = pk_p.simular_con_estados(t_grid, all_p_abs)
    cp_r, ce_r, x_r = pk_r.simular_con_estados(t_grid, all_r_abs)

    # Transicion por isobola (mantener efecto) o co-agente en vivo (excluyentes entre si)
    if mantener_efecto_transicion and modo_itci == 'efecto' and t_ef_exact > 0.0:
        _gas_p_iso = bool(getattr(pk_p, 'es_gas', False))
        _gas_r_iso = bool(getattr(pk_r, 'es_gas', False))
        _co_side = None
        if (not _gas_p_iso) and _gas_r_iso:
            _co_side = 'x'
        elif _gas_p_iso and (not _gas_r_iso):
            _co_side = 'y'
        elif (not _gas_p_iso) and (not _gas_r_iso):
            _dx_iso = ce_p_new - float(x_p_ini[3])
            _dy_iso = ce_r_new - float(x_r_ini[3])
            if _dx_iso > 0.05 and _dy_iso < -0.05:
                _co_side = 'y'
            elif _dy_iso > 0.05 and _dx_iso < -0.05:
                _co_side = 'x'
            else:
                _co_side = 'x' if float(getattr(pk_p, 'ke0', 0.2)) >= float(getattr(pk_r, 'ke0', 0.2)) else 'y'
        if _co_side == 'y':
            _s_p_g = cp_p if (_gas_p_iso and usa_et) else ce_p
            _cmax_y_iso = max(float(res.ce_remi_obj) * 2.2, ce_r_new * 2.2, float(META_IV_OBJ[fy].get('ce_xlim_iso', 12.0)))
            r_fut_abs, _, _ = _disenar_transicion_isobola_f2(
                pk_co=pk_r, x_ini_co=x_r_ini, t_inicio=t_ef_exact, ce_obj2_co=ce_r_new,
                ce_guide_grid=_s_p_g, t_grid=t_grid, sup_f2=sup_new, p_target_f2=float(p_target_new),
                co_es_x=False, t_trans_min=t_trans_min, sobretiro_cp_pct=float(cy_cfg['sobretiro']),
                max_tasa_abs_min=max_r_abs, factor_tasa_clinica=fr_clin,
                paso_tasa_clinica=pr_clin, c_max_co=_cmax_y_iso, t_max_global=T_MAX_SIM_MIN, dt=dt
            )
            r_fut_clin = _convertir_perfs_a_unidad(r_fut_abs, fy, cy_cfg['unidad'], pac.peso, _dil_r_dyn)
            all_r_abs = r_past_abs + r_fut_abs
            all_r_clin = r_past_clin + r_fut_clin
            cp_r, ce_r, x_r = pk_r.simular_con_estados(t_grid, all_r_abs)
        elif _co_side == 'x':
            _s_r_g = cp_r if (_gas_r_iso and usa_et) else ce_r
            _cmax_x_iso = max(float(res.ce_prop_obj) * 2.2, ce_p_new * 2.2, float(META_IV_OBJ[fx].get('ce_xlim_iso', 10.0)))
            p_fut_abs, _, _ = _disenar_transicion_isobola_f2(
                pk_co=pk_p, x_ini_co=x_p_ini, t_inicio=t_ef_exact, ce_obj2_co=ce_p_new,
                ce_guide_grid=_s_r_g, t_grid=t_grid, sup_f2=sup_new, p_target_f2=float(p_target_new),
                co_es_x=True, t_trans_min=t_trans_min, sobretiro_cp_pct=float(cx_cfg['sobretiro']),
                max_tasa_abs_min=max_p_abs, factor_tasa_clinica=fp_clin,
                paso_tasa_clinica=pp_clin, c_max_co=_cmax_x_iso, t_max_global=T_MAX_SIM_MIN, dt=dt
            )
            p_fut_clin = _convertir_perfs_a_unidad(p_fut_abs, fx, cx_cfg['unidad'], pac.peso, _dil_p_dyn)
            all_p_abs = p_past_abs + p_fut_abs
            all_p_clin = p_past_clin + p_fut_clin
            cp_p, ce_p, x_p = pk_p.simular_con_estados(t_grid, all_p_abs)
    elif relevo_dinamico and modo_itci == 'efecto':
        es_gas_p = getattr(pk_p, 'es_gas', False)
        es_gas_r = getattr(pk_r, 'es_gas', False)
        tgt_ef = float(p_target_new if es_ind else p_target_new * 100.0)
        if es_gas_p and not es_gas_r:
            sx_ref = cp_p if usa_et else ce_p
            def _fn_r_comp(a, b, idx_b):
                t_ref = a + (0.65 if idx_b == 0 else 0.5) * (b - a)
                k_t = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                lo, hi = 0.0, max(ce_r_new * 2.2, 12.0)
                xv = float(sx_ref[k_t])
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    val = float(np.asarray(sup_new.probabilidad(xv, mid), dtype=float).ravel()[0])
                    if es_ind:
                        if val > tgt_ef: lo = mid
                        else: hi = mid
                    else:
                        if val < tgt_ef: lo = mid
                        else: hi = mid
                return float(np.clip(0.5 * (lo + hi), 0.0, max(ce_r_new * 2.0, 12.0)))
            r_fut_abs, _, _ = _disenar_infusiones_fase2_causales(
                pk=pk_r, x_ini=x_r_ini, t_inicio=t_ef_exact, ce_obj2=ce_r_new,
                t_llegada_min=t_trans_min, max_pasos=int(cy_cfg['n_inf']),
                sobretiro_cp_pct=float(cy_cfg['sobretiro']), max_tasa_abs_min=max_r_abs,
                factor_tasa_clinica=fr_clin, paso_tasa_clinica=pr_clin,
                t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=_fn_r_comp
            )
            r_fut_clin = _convertir_perfs_a_unidad(r_fut_abs, fy, cy_cfg['unidad'], pac.peso, _dil_r_dyn)
            all_r_abs = r_past_abs + r_fut_abs
            all_r_clin = r_past_clin + r_fut_clin
            cp_r, ce_r, x_r = pk_r.simular_con_estados(t_grid, all_r_abs)
        elif es_gas_r and not es_gas_p:
            sy_ref = cp_r if usa_et else ce_r
            def _fn_p_comp(a, b, idx_b):
                t_ref = a + (0.65 if idx_b == 0 else 0.5) * (b - a)
                k_t = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
                lo, hi = 0.0, max(ce_p_new * 2.2, 10.0)
                yv = float(sy_ref[k_t])
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    val = float(np.asarray(sup_new.probabilidad(mid, yv), dtype=float).ravel()[0])
                    if es_ind:
                        if val > tgt_ef: lo = mid
                        else: hi = mid
                    else:
                        if val < tgt_ef: lo = mid
                        else: hi = mid
                return float(np.clip(0.5 * (lo + hi), 0.0, max(ce_p_new * 2.0, 10.0)))
            p_fut_abs, _, _ = _disenar_infusiones_fase2_causales(
                pk=pk_p, x_ini=x_p_ini, t_inicio=t_ef_exact, ce_obj2=ce_p_new,
                t_llegada_min=t_trans_min, max_pasos=int(cx_cfg['n_inf']),
                sobretiro_cp_pct=float(cx_cfg['sobretiro']), max_tasa_abs_min=max_p_abs,
                factor_tasa_clinica=fp_clin, paso_tasa_clinica=pp_clin,
                t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=_fn_p_comp
            )
            p_fut_clin = _convertir_perfs_a_unidad(p_fut_abs, fx, cx_cfg['unidad'], pac.peso, _dil_p_dyn)
            all_p_abs = p_past_abs + p_fut_abs
            all_p_clin = p_past_clin + p_fut_clin
            cp_p, ce_p, x_p = pk_p.simular_con_estados(t_grid, all_p_abs)

    # Mantener el pasado intacto bit-a-bit y actualizar solo [idx_ef:]
    res.cp_prop[idx_ef:] = cp_p[idx_ef:]
    res.ce_prop[idx_ef:] = ce_p[idx_ef:]
    res.x_prop[idx_ef:] = x_p[idx_ef:]
    res.cp_remi[idx_ef:] = cp_r[idx_ef:]
    res.ce_remi[idx_ef:] = ce_r[idx_ef:]
    res.x_remi[idx_ef:] = x_r[idx_ef:]
    res.inf_prop_clin = all_p_clin
    res.inf_remi_clin = all_r_clin

    sx_ef = res.cp_prop[idx_ef:] if (getattr(pk_p, 'es_gas', False) and usa_et) else res.ce_prop[idx_ef:]
    sy_ef = res.cp_remi[idx_ef:] if (getattr(pk_r, 'es_gas', False) and usa_et) else res.ce_remi[idx_ef:]
    res.prob_efecto[idx_ef:] = np.asarray(sup_new.probabilidad(sx_ef, sy_ef), dtype=float)
    if not preservar_fase2:
        res.fase2_activa = True
        res.t_fase2_min = t_ef_exact
        res.sup_fase2_nombre = sup_new.nombre
        res.p_target_fase2 = float(p_ef_new if es_ind else np.clip(p_ef_new / 100.0, 0.01, 0.999))
        res.ce_prop_obj2 = ce_p_new
        res.ce_remi_obj2 = ce_r_new
        res.p_efectivo_f2 = p_ef_new
    return res, ce_p_new, ce_r_new, p_ef_new


def _replanificar_itci_dinamico_3f(
    res: ResultadoPlanTriple,
    pac: Paciente,
    sup_new: SuperficieTriple,
    t_ef: float,
    modo_itci: str,
    p_target_new: float,
    pct_op_new: float,
    fondo_idx: int,
    bal_idx: int,
    ce_fondo: float,
    ce_x_man: float,
    ce_y_man: float,
    ce_z_man: float,
    t_trans_min: float,
    relevo_dinamico: bool,
    dx: dict,
    dy: dict,
    dz: dict,
    dt: float = 0.1,
    preservar_fase2: bool = False
) -> Tuple[ResultadoPlanTriple, float, float, float, float]:
    """Congela [0, t_ef] y replanifica causalmente [t_ef -> 1440] desde el estado real en t_ef (3F)."""
    fx, fy, fz = res.farmaco_x, res.farmaco_y, res.farmaco_z
    tc = TRIPLETES_OBJETIVO[(fx, fy, fz)]
    pk_x, pk_y, pk_z = res.pk_x, res.pk_y, res.pk_z
    t_grid = res.t
    idx_ef = int(np.clip(round(t_ef / dt), 1, len(t_grid) - 2))
    t_ef_exact = float(t_grid[idx_ef])

    x_past_abs = filtrar_infusiones_hasta(res.inf_x_abs, t_ef_exact)
    x_past_clin = filtrar_infusiones_hasta(res.inf_x_clin, t_ef_exact)
    y_past_abs = filtrar_infusiones_hasta(res.inf_y_abs, t_ef_exact)
    y_past_clin = filtrar_infusiones_hasta(res.inf_y_clin, t_ef_exact)
    z_past_abs = filtrar_infusiones_hasta(res.inf_z_abs, t_ef_exact)
    z_past_clin = filtrar_infusiones_hasta(res.inf_z_clin, t_ef_exact)

    xi_ini = res.x_x[idx_ef].copy()
    yi_ini = res.x_y[idx_ef].copy()
    zi_ini = res.x_z[idx_ef].copy()

    sup_new.edad_ref = float(pac.edad)
    usa_et_z = bool(getattr(pk_z, 'es_gas', False) and _modelo_usa_etsev(sup_new.nombre))
    es_ind = bool(getattr(sup_new, 'es_indice', False))
    lims3 = [float(tc['x_lim']), float(tc['y_lim']), float(tc['z_lim'])]

    if modo_itci == 'concentracion':
        c_new = [max(0.0, float(ce_x_man)), max(0.0, float(ce_y_man)), max(0.0, float(ce_z_man))]
        p_ef_new = float(np.asarray(sup_new.evaluar(c_new[0], c_new[1], c_new[2], pac.edad), dtype=float).ravel()[0])
    else:
        fi = int(fondo_idx)
        bi = int(bal_idx)
        si = [i for i in (0, 1, 2) if i not in (fi, bi)][0]
        tgt_val = float(p_target_new if es_ind else p_target_new * 100.0)
        b_grid = np.linspace(0.05 * lims3[bi], 0.90 * lims3[bi], 65)
        pts_b, pts_s = [], []
        for bv in b_grid:
            lo, hi = 0.0, lims3[si] * 1.15
            def _ev_s(sv):
                arr = [0.0, 0.0, 0.0]
                arr[fi] = float(ce_fondo)
                arr[bi] = float(bv)
                arr[si] = float(sv)
                return float(np.asarray(sup_new.evaluar(arr[0], arr[1], arr[2], pac.edad), dtype=float).ravel()[0])
            v_lo, v_hi = _ev_s(lo), _ev_s(hi)
            alcanza = (v_hi <= tgt_val <= v_lo) if es_ind else (v_lo <= tgt_val <= v_hi)
            if not alcanza:
                continue
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                vm = _ev_s(mid)
                if es_ind:
                    if vm > tgt_val: lo = mid
                    else: hi = mid
                else:
                    if vm < tgt_val: lo = mid
                    else: hi = mid
            pts_b.append(float(bv))
            pts_s.append(float(0.5 * (lo + hi)))
        if len(pts_b) < 2:
            raise ValueError(f"Meta {tgt_val:.1f} no alcanzable con { [fx, fy, fz][fi] } = {ce_fondo:.2f}.")
        idx_f = (np.clip(pct_op_new, 0.0, 100.0) / 100.0) * (len(pts_b) - 1)
        j0 = int(np.floor(idx_f))
        j1 = min(len(pts_b) - 1, j0 + 1)
        w2 = idx_f - j0
        c_new = [0.0, 0.0, 0.0]
        c_new[fi] = float(ce_fondo)
        c_new[bi] = float(pts_b[j0] * (1.0 - w2) + pts_b[j1] * w2)
        c_new[si] = float(pts_s[j0] * (1.0 - w2) + pts_s[j1] * w2)
        p_ef_new = tgt_val

    ce_x_n, ce_y_n, ce_z_n = c_new[0], c_new[1], c_new[2]

    def _plan_uno(f_nom, pk_o, x_ini_o, ce_tgt, cfg_d, dil_o, usa_et_o=False, ce_fn=None):
        if float(ce_tgt) <= 1e-6 and ce_fn is None:
            return [(t_ef_exact, T_MAX_SIM_MIN, 0.0)], [(t_ef_exact, T_MAX_SIM_MIN, 0.0)], 0.0
        if getattr(pk_o, 'es_gas', False):
            pk_o.objetivo_en_et = usa_et_o
            return pk_o.disenar_tramos_fase2_causales(
                x_ini=x_ini_o, t_inicio=t_ef_exact, ce_obj2=ce_tgt,
                t_llegada_min=t_trans_min, max_pasos=int(cfg_d['n_inf']),
                sobretiro_pct=float(cfg_d['sobretiro']), val_max=float(cfg_d['max_tasa']),
                t_max_global=T_MAX_SIM_MIN, dt=dt
            )
        f_cl, p_cl, m_abs = _parametros_tasa_iv(
            f_nom, cfg_d['unidad'], pac.peso, float(dil_o),
            float(cfg_d['max_tasa']), float(cfg_d.get('flujo_max', 1200.0))
        )
        _pa, _, _tp = _disenar_infusiones_fase2_causales(
            pk=pk_o, x_ini=x_ini_o, t_inicio=t_ef_exact, ce_obj2=ce_tgt,
            t_llegada_min=t_trans_min, max_pasos=int(cfg_d['n_inf']),
            sobretiro_cp_pct=float(cfg_d['sobretiro']), max_tasa_abs_min=m_abs,
            factor_tasa_clinica=f_cl, paso_tasa_clinica=p_cl,
            t_max_global=T_MAX_SIM_MIN, dt=dt, ce_obj2_fn=ce_fn
        )
        _pc = _convertir_perfs_a_unidad(_pa, f_nom, cfg_d['unidad'], pac.peso, float(dil_o))
        return _pa, _pc, _tp

    xf_abs, xf_clin, _ = _plan_uno(fx, pk_x, xi_ini, ce_x_n, dx, dx['dil'])
    yf_abs, yf_clin, _ = _plan_uno(fy, pk_y, yi_ini, ce_y_n, dy, dy['dil'])
    zf_abs, zf_clin, _ = _plan_uno(fz, pk_z, zi_ini, ce_z_n, dz, dz['dil'], usa_et_o=usa_et_z)

    all_x_abs, all_x_clin = x_past_abs + xf_abs, x_past_clin + xf_clin
    all_y_abs, all_y_clin = y_past_abs + yf_abs, y_past_clin + yf_clin
    all_z_abs, all_z_clin = z_past_abs + zf_abs, z_past_clin + zf_clin

    cp_x, ce_x, xx = pk_x.simular_con_estados(t_grid, all_x_abs)
    cp_y, ce_y, xy = pk_y.simular_con_estados(t_grid, all_y_abs)
    cp_z, ce_z, xz = pk_z.simular_con_estados(t_grid, all_z_abs)

    # Co-agente en vivo para 3F (farmaco IV rapido compensa desviacion de gas / farmaco lento)
    if relevo_dinamico and modo_itci == 'efecto':
        sz_ref = cp_z if usa_et_z else ce_z
        c_ser = [ce_x, ce_y, sz_ref]
        f_noms = [fx, fy, fz]
        pks3 = [pk_x, pk_y, pk_z]
        si_c = [i for i in (0, 1, 2) if i not in (int(fondo_idx), int(bal_idx))][0]
        comp_i = si_c if (f_noms[si_c] in ('Propofol', 'Remifentanilo') and not getattr(pks3[si_c], 'es_gas', False)) else 0
        tgt_ef = float(p_target_new if es_ind else p_target_new * 100.0)
        c_max_c = max(c_new[comp_i] * 2.2, lims3[comp_i] * 1.15)

        def _fn_c3(a, b, idx_b):
            t_ref = a + (0.65 if idx_b == 0 else 0.5) * (b - a)
            k_t = min(len(t_grid) - 1, max(0, int(round(t_ref / dt))))
            lo, hi = 0.0, float(c_max_c)
            vb = [float(c_ser[0][k_t]), float(c_ser[1][k_t]), float(c_ser[2][k_t])]
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                vb[comp_i] = mid
                val = float(np.asarray(sup_new.evaluar(vb[0], vb[1], vb[2], pac.edad), dtype=float).ravel()[0])
                if es_ind:
                    if val > tgt_ef: lo = mid
                    else: hi = mid
                else:
                    if val < tgt_ef: lo = mid
                    else: hi = mid
            return float(np.clip(0.5 * (lo + hi), 0.0, float(c_max_c)))

        if comp_i == 0:
            xf_abs, xf_clin, _ = _plan_uno(fx, pk_x, xi_ini, ce_x_n, dx, dx['dil'], ce_fn=_fn_c3)
            all_x_abs, all_x_clin = x_past_abs + xf_abs, x_past_clin + xf_clin
            cp_x, ce_x, xx = pk_x.simular_con_estados(t_grid, all_x_abs)
        elif comp_i == 1:
            yf_abs, yf_clin, _ = _plan_uno(fy, pk_y, yi_ini, ce_y_n, dy, dy['dil'], ce_fn=_fn_c3)
            all_y_abs, all_y_clin = y_past_abs + yf_abs, y_past_clin + yf_clin
            cp_y, ce_y, xy = pk_y.simular_con_estados(t_grid, all_y_abs)

    res.cp_x[idx_ef:] = cp_x[idx_ef:]; res.ce_x[idx_ef:] = ce_x[idx_ef:]; res.x_x[idx_ef:] = xx[idx_ef:]
    res.cp_y[idx_ef:] = cp_y[idx_ef:]; res.ce_y[idx_ef:] = ce_y[idx_ef:]; res.x_y[idx_ef:] = xy[idx_ef:]
    res.cp_z[idx_ef:] = cp_z[idx_ef:]; res.ce_z[idx_ef:] = ce_z[idx_ef:]; res.x_z[idx_ef:] = xz[idx_ef:]
    res.inf_x_abs = all_x_abs; res.inf_x_clin = all_x_clin
    res.inf_y_abs = all_y_abs; res.inf_y_clin = all_y_clin
    res.inf_z_abs = all_z_abs; res.inf_z_clin = all_z_clin

    sz_ef = res.cp_z[idx_ef:] if usa_et_z else res.ce_z[idx_ef:]
    res.prob_efecto[idx_ef:] = np.asarray(sup_new.evaluar(res.ce_x[idx_ef:], res.ce_y[idx_ef:], sz_ef, pac.edad), dtype=float)
    if not preservar_fase2:
        res.fase2_activa = True
        res.t_fase2_min = t_ef_exact
        res.sup_fase2_nombre = sup_new.nombre
        res.p_target_fase2 = float(p_ef_new if es_ind else np.clip(p_ef_new / 100.0, 0.01, 0.999))
        res.ce_x_obj2 = ce_x_n
        res.ce_y_obj2 = ce_y_n
        res.ce_z_obj2 = ce_z_n
        res.p_efectivo_f2 = p_ef_new
    return res, ce_x_n, ce_y_n, ce_z_n, p_ef_new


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

                r_adm = min(r_tasa, r_ov, r_ce)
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
                    elif es_se and r_ov < r_tasa - 1e-9:
                        best_mot_tc = ('sin sobretiro Cp' if sobretiro_pct <= 1e-6 else 'Sobretiro Cp')
                    else:
                        best_mot_tc = motivo_tasa

            ult_motivo = best_mot_tc
            if best_c_at >= c_meta:
                return t_cand, ult_motivo, False
        return t_max_busq, ult_motivo, True



def _max_tasa_abs_y_motivo_multi(farm_nom: str, pk_obj, cfg_d: dict, peso: float) -> Tuple[float, str, bool, bool]:
    """Devuelve (max_tasa_abs, motivo_tasa, es_gas, es_pbpk) coherente con resolver_objetivo_interaccion/triple."""
    es_gas = bool(getattr(pk_obj, 'es_gas', False))
    if es_gas:
        es_pbpk = bool(getattr(pk_obj, 'es_pbpk', False))
        return float(cfg_d['max_tasa']), ('Dial máx' if es_pbpk else 'Tope et'), True, es_pbpk
    t_clin = _tasa_max_interna_iv(farm_nom, float(cfg_d['max_tasa']), float(peso))
    t_fluj = _flujo_max_interno_iv(farm_nom, float(cfg_d.get('flujo_max', 1200.0)), float(cfg_d['dil']))
    if t_fluj < t_clin - 1e-9:
        return t_fluj, 'Flujo bomba', False, False
    return t_clin, 'Tope carga', False, False


def _calcular_t_min_alcanzable_multi(
    especs: list,
    dt: float = 0.1,
    t_max_busq: float = 30.0,
) -> Tuple[float, str, bool]:
    """Calcula el tiempo minimo alcanzable conjunto (maximo entre farmacos activos) en iTCI 2F/3F.
    Cada elemento de especs es un dict con:
      nombre, pk, cfg_d, peso, c_obj, x_ini (opcional).
    Retorna: (t_min_raw, motivo_con_farmaco, supero_techo_busq).
    """
    t_best = 1.0
    mot_best = 'en objetivo'
    farm_best = ''
    any_cap = False
    for esp in especs:
        pk_o = esp['pk']
        c_obj = max(0.0, float(esp['c_obj']))
        max_abs, mot_tasa, es_gas, es_pbpk = _max_tasa_abs_y_motivo_multi(
            esp['nombre'], pk_o, esp['cfg_d'], esp['peso']
        )
        ov_pct = float(esp['cfg_d']['sobretiro'])
        if es_gas and not es_pbpk:
            ov_pct = 0.0
        t_i, mot_i, cap_i = _calcular_t_min_alcanzable_1f(
            pk_ctrl=pk_o, es_gas=es_gas, es_pbpk=es_pbpk, modo_plasma=False,
            c_obj=c_obj, sobretiro_pct=ov_pct, max_tasa_abs=max_abs,
            motivo_tasa=mot_tasa, x_ini=esp.get('x_ini', None),
            dt=dt, t_max_busq=t_max_busq
        )
        if cap_i:
            any_cap = True
        if (cap_i and not (t_best >= t_max_busq and any_cap)) or (t_i > t_best + 1e-9) or (farm_best == '' and mot_i != 'en objetivo'):
            t_best = float(t_i)
            mot_best = mot_i
            farm_best = str(esp['nombre'])
    if mot_best == 'en objetivo' or not farm_best:
        return t_best, 'en objetivo', any_cap
    return t_best, f"{farm_best}: {mot_best}", any_cap

def _evaluar_costo_estabilidad_iv(
    pk_ctrl,
    c_obj: float,
    t_cand: float,
    t_step_min: float,
    sobretiro_pct: float,
    max_tasa_abs: float,
    fac_dis: float,
    paso_dis: float,
    max_pasos: int = 12,
    x_ini=None,
) -> Tuple[float, float]:
    """Evalua el error de estabilidad post-llegada (RMSE%, pico%, brecha |Cp-Ce*|, error llegada + penalizacion temporal)."""
    t_win = max(45.0, float(t_cand) + 30.0)
    dt_e = 0.2
    if x_ini is None:
        pa, _ = _disenar_infusiones_causales(
            pk=pk_ctrl, ce_obj=float(c_obj), t_llegada_min=float(t_cand),
            max_pasos=int(max_pasos), sobretiro_cp_pct=float(sobretiro_pct),
            max_tasa_abs_min=float(max_tasa_abs),
            factor_tasa_clinica=float(fac_dis), paso_tasa_clinica=float(paso_dis),
            t_max_global=t_win, dt=dt_e
        )
        t_ev = np.arange(0.0, t_win + dt_e * 0.5, dt_e)
        cp, ce, _ = pk_ctrl.simular_con_estados(t_ev, pa)
    else:
        pa, _, _ = _disenar_infusiones_fase2_causales(
            pk=pk_ctrl, x_ini=np.asarray(x_ini, dtype=float), t_inicio=0.0,
            ce_obj2=float(c_obj), t_llegada_min=float(t_cand),
            max_pasos=int(max_pasos), sobretiro_cp_pct=float(sobretiro_pct),
            max_tasa_abs_min=float(max_tasa_abs),
            factor_tasa_clinica=float(fac_dis), paso_tasa_clinica=float(paso_dis),
            t_max_global=t_win, dt=dt_e
        )
        t_ev = np.arange(0.0, t_win + dt_e * 0.5, dt_e)
        Phi_e, Gamma_e = pk_ctrl.discretizar(dt_e)
        n_ev = len(t_ev)
        u_ev = np.zeros(n_ev, dtype=float)
        for a, b, r in pa:
            if r <= 0.0:
                continue
            ov_ev = np.maximum(0.0, np.minimum(t_ev + dt_e, b) - np.maximum(t_ev, a))
            u_ev += float(r) * (ov_ev / dt_e)
        x_cur = np.asarray(x_ini, dtype=float).copy()
        cp = np.zeros(n_ev, dtype=float)
        ce = np.zeros(n_ev, dtype=float)
        for k in range(n_ev):
            cp[k] = x_cur[0] / pk_ctrl.v1
            ce[k] = x_cur[3]
            if k < n_ev - 1:
                x_cur = Phi_e @ x_cur + Gamma_e * u_ev[k]
    idx_arr = min(len(t_ev) - 1, max(0, int(round(float(t_cand) / dt_e))))
    seg = ce[idx_arr:]
    err_rel = (seg - float(c_obj)) / max(1e-9, float(c_obj)) * 100.0
    rmse = float(np.sqrt(np.mean(err_rel ** 2)))
    max_dev = float(np.max(np.abs(err_rel)))
    cp_gap = abs(float(cp[idx_arr]) - float(c_obj)) / max(1e-9, float(c_obj)) * 100.0
    ce_arr = abs(float(ce[idx_arr]) - float(c_obj)) / max(1e-9, float(c_obj)) * 100.0
    costo = rmse + 0.35 * max_dev + 0.05 * cp_gap + 0.25 * ce_arr + 0.65 * max(0.0, float(t_cand) - float(t_step_min))
    return float(costo), float(rmse)


def _evaluar_costo_estabilidad_gas(
    pk_ctrl,
    c_obj: float,
    t_cand: float,
    t_step_min: float,
    sobretiro_pct: float,
    max_tasa_abs: float,
    max_pasos: int = 12,
    x_ini=None,
) -> Tuple[float, float]:
    """Evalua estabilidad post-llegada para inhalatorios (manteniendo dial estricto de 0.5%)."""
    t_win = max(45.0, float(t_cand) + 30.0)
    dt_e = 0.1
    t_fi_prev = float(getattr(pk_ctrl, 't_fgf_ind_fin', 0.0))
    tr_f_prev = list(getattr(pk_ctrl, 'tramos_fgf', []))
    try:
        if x_ini is None:
            pa, _ = pk_ctrl.disenar_tramos_causales(
                ce_obj=float(c_obj), t_llegada_min=float(t_cand),
                max_pasos=int(max_pasos), sobretiro_pct=float(sobretiro_pct),
                val_max=float(max_tasa_abs), t_max_global=t_win, dt=dt_e
            )
            t_ev = np.arange(0.0, t_win + dt_e * 0.5, dt_e)
            et, ce, _ = pk_ctrl.simular_con_estados(t_ev, pa)
        else:
            pa, _, _ = pk_ctrl.disenar_tramos_fase2_causales(
                x_ini=np.asarray(x_ini, dtype=float), t_inicio=0.0,
                ce_obj2=float(c_obj), t_llegada_min=float(t_cand),
                max_pasos=int(max_pasos), sobretiro_pct=float(sobretiro_pct),
                val_max=float(max_tasa_abs), t_max_global=t_win, dt=dt_e
            )
            t_ev = np.arange(0.0, t_win + dt_e * 0.5, dt_e)
            n_ev = len(t_ev)
            y_cur = np.asarray(x_ini, dtype=float).copy()
            et = np.zeros(n_ev, dtype=float)
            ce = np.zeros(n_ev, dtype=float)
            et[0] = max(0.0, float(y_cur[3])) if pk_ctrl.es_pbpk else max(0.0, float(y_cur[1] if len(y_cur) > 1 else y_cur[0]))
            ce[0] = pk_ctrl._ce_actual(y_cur)
            k_cur = 0
            for a, b, v in pa:
                k_end = min(n_ev - 1, max(k_cur, int(round(b / dt_e))))
                n_s = k_end - k_cur
                if n_s <= 0:
                    continue
                fgf_seg = pk_ctrl.fgf_en_tiempo(a + 1e-4)
                et_b, ce_b, y_cur = pk_ctrl._propagar_bloque(y_cur, float(v), n_s, dt_e, fgf_lmin=fgf_seg)
                et[k_cur + 1:k_end + 1] = et_b[:n_s]
                ce[k_cur + 1:k_end + 1] = ce_b[:n_s]
                k_cur = k_end
            if k_cur < n_ev - 1:
                et[k_cur + 1:] = et[k_cur]
                ce[k_cur + 1:] = ce[k_cur]
    finally:
        pk_ctrl.t_fgf_ind_fin = t_fi_prev
        pk_ctrl.tramos_fgf = tr_f_prev
    idx_arr = min(len(t_ev) - 1, max(0, int(round(float(t_cand) / dt_e))))
    seg = ce[idx_arr:]
    err_rel = (seg - float(c_obj)) / max(1e-9, float(c_obj)) * 100.0
    rmse = float(np.sqrt(np.mean(err_rel ** 2)))
    max_dev = float(np.max(np.abs(err_rel)))
    ce_arr = abs(float(ce[idx_arr]) - float(c_obj)) / max(1e-9, float(c_obj)) * 100.0
    costo = rmse + 0.35 * max_dev + 0.25 * ce_arr + 0.65 * max(0.0, float(t_cand) - float(t_step_min))
    return float(costo), float(rmse)



def _calcular_t_opt_estable_multi(
    items: List[dict],
    t_min_raw: float,
) -> Tuple[float, Optional[float]]:
    """Calcula el tiempo de llegada compartido optimo (pasos 0.5 min) para 2F o 3F iTCI."""
    t_step_min = max(1.0, min(30.0, float(np.ceil(float(t_min_raw) / 0.5 - 1e-9) * 0.5)))
    if t_step_min >= 29.5:
        return t_step_min, None
    eval_items = []
    for it in items:
        pk_i = it['pk']
        es_gas_i = bool(getattr(pk_i, 'es_gas', False))
        c_obj = float(it.get('c_obj', 0.0) or 0.0)
        if c_obj <= 1e-9:
            continue
        x_ini = it.get('x_ini', None)
        if x_ini is not None:
            c_ini_i = float(pk_i._ce_actual(np.asarray(x_ini, dtype=float))) if es_gas_i else float(np.asarray(x_ini, dtype=float)[3])
            es_desc = bool(c_ini_i >= c_obj - 1e-6)
        else:
            es_desc = False
        cfg_d = it['cfg_d']
        peso = float(it['peso'])
        nombre = str(it['nombre'])
        if es_gas_i:
            fd, pd = 1.0, (0.5 if bool(getattr(pk_i, 'es_pbpk', False)) else 0.1)
        else:
            dil_i = float(cfg_d.get('dil', 1000.0))
            fd, pd = _diseno_fac_paso_iv(nombre, str(cfg_d.get('unidad', 'ml/h')), peso, dil_i)
        max_abs = float(_max_tasa_abs_y_motivo_multi(nombre, pk_i, cfg_d, peso)[0])
        eval_items.append((pk_i, es_gas_i, c_obj, float(cfg_d.get('sobretiro', 80.0 if es_gas_i else 40.0)), max_abs, fd, pd, int(cfg_d.get('n_inf', 12)), x_ini, es_desc))
    if not eval_items:
        return t_step_min, None
    todos_desc = all(it[-1] for it in eval_items)
    if todos_desc:
        t_opt_desc = t_step_min
        dt_d = 0.1
        n_lim = int(round(30.0 / dt_d))
        for pk_i, es_gas_i, c_obj, ov_i, max_abs, fd, pd, n_inf, x_ini, _ in eval_items:
            if x_ini is None:
                continue
            try:
                x0_arr = np.asarray(x_ini, dtype=float)
                c_ini_i = float(pk_i._ce_actual(x0_arr)) if es_gas_i else float(x0_arr[3])
                c_meta_d = float(c_obj) + 0.05 * (c_ini_i - float(c_obj))
                t_anti_i = t_step_min
                if es_gas_i and getattr(pk_i, 'es_pbpk', False):
                    fgf_lav = float(getattr(pk_i, 'fgf_ind_lmin', pk_i.fgf_lmin)) if getattr(pk_i, 'fgf_auto', False) else float(getattr(pk_i, 'fgf_lmin', 1.0))
                    pasos_p, x_p = pk_i.calcular_pausa_tci_anticipada(
                        y_ini=x0_arr, ce_obj_bajo=float(c_obj), val_max=8.0,
                        max_pausa_min=30.0, dt=dt_d, fgf_lav_lmin=fgf_lav
                    )
                    if float(x_p[7]) <= c_meta_d:
                        t_anti_i = pasos_p * dt_d
                    else:
                        fgf_sost = float(np.clip(2.0, getattr(pk_i, 'fgf_min_lmin', 0.5), getattr(pk_i, 'fgf_max_mant_lmin', 4.0))) if getattr(pk_i, 'fgf_auto', False) else float(getattr(pk_i, 'fgf_lmin', 2.0))
                        dial_sost = float(np.clip(max(0.5, np.ceil(float(c_obj) / 0.5 - 1e-9) * 0.5 + 0.5), 0.0, 8.0))
                        _, ce_post, _ = pk_i._propagar_bloque(x_p, dial_sost, max(1, n_lim - pasos_p), dt_d, fgf_lmin=fgf_sost)
                        t_anti_i = 30.0
                        for j_d in range(len(ce_post)):
                            if float(ce_post[j_d]) <= c_meta_d:
                                t_anti_i = (pasos_p + j_d + 1) * dt_d
                                break
                elif not es_gas_i:
                    Phi_d, Gamma_d = pk_i.discretizar(dt_d)
                    pasos_p, x_p = pk_i.calcular_pausa_tci_anticipada(
                        x_ini=x0_arr, ce_obj_bajo=float(c_obj),
                        factor_clin=fd, paso_clin=pd, max_pausa_min=30.0, dt=dt_d
                    )
                    if float(x_p[3]) <= c_meta_d:
                        t_anti_i = pasos_p * dt_d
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
                        r_clin_d = max(0.0, redondear_paso(r_raw_d * fd, pd))
                        r_abs_d = r_clin_d / fd if fd > 1e-12 else r_raw_d
                        x_c = x_p.copy()
                        t_anti_i = 30.0
                        for j_d in range(1, max(1, n_lim - pasos_p) + 1):
                            x_c = Phi_d @ x_c + Gamma_d * r_abs_d
                            if float(x_c[3]) <= c_meta_d:
                                t_anti_i = (pasos_p + j_d) * dt_d
                                break
                t_opt_desc = max(t_opt_desc, min(30.0, float(np.ceil(t_anti_i / 0.5 - 1e-9) * 0.5)))
            except Exception:
                pass
        rmses_d = []
        for pk_i, es_gas_i, c_obj, ov_i, max_abs, fd, pd, n_inf, x_ini, _ in eval_items:
            try:
                if es_gas_i:
                    _, ri = _evaluar_costo_estabilidad_gas(
                        pk_ctrl=pk_i, c_obj=c_obj, t_cand=t_opt_desc, t_step_min=t_step_min,
                        sobretiro_pct=ov_i, max_tasa_abs=max_abs, max_pasos=n_inf, x_ini=x_ini
                    )
                else:
                    _, ri = _evaluar_costo_estabilidad_iv(
                        pk_ctrl=pk_i, c_obj=c_obj, t_cand=t_opt_desc, t_step_min=t_step_min,
                        sobretiro_pct=ov_i, max_tasa_abs=max_abs,
                        fac_dis=fd, paso_dis=pd, max_pasos=n_inf, x_ini=x_ini
                    )
                rmses_d.append(ri)
            except Exception:
                pass
        return float(t_opt_desc), (float(np.mean(rmses_d)) if rmses_d else None)
    eval_items = [it[:-1] for it in eval_items if not it[-1]]
    t_hi = min(30.0, max(t_step_min + 3.0, min(15.0, t_step_min + 4.5)))
    t_cands = np.arange(t_step_min, t_hi + 1e-6, 0.5)
    best_j = None
    best_t = t_step_min
    best_rmse = None
    for tc in t_cands:
        j_sum = 0.0
        rmses = []
        ok = True
        for pk_i, es_gas_i, c_obj, ov_i, max_abs, fd, pd, n_inf, x_ini in eval_items:
            try:
                if es_gas_i:
                    ji, ri = _evaluar_costo_estabilidad_gas(
                        pk_ctrl=pk_i, c_obj=c_obj, t_cand=float(tc), t_step_min=t_step_min,
                        sobretiro_pct=ov_i, max_tasa_abs=max_abs, max_pasos=n_inf, x_ini=x_ini
                    )
                else:
                    ji, ri = _evaluar_costo_estabilidad_iv(
                        pk_ctrl=pk_i, c_obj=c_obj, t_cand=float(tc), t_step_min=t_step_min,
                        sobretiro_pct=ov_i, max_tasa_abs=max_abs,
                        fac_dis=fd, paso_dis=pd, max_pasos=n_inf, x_ini=x_ini
                    )
                j_sum += ji
                rmses.append(ri)
            except Exception:
                ok = False
                break
        if ok and rmses:
            j_avg = j_sum / len(rmses)
            if best_j is None or j_avg < best_j - 1e-9:
                best_j = j_avg
                best_t = float(tc)
                best_rmse = float(np.mean(rmses))
    return float(best_t), best_rmse



# =============================================================================
# WRAPPERS API HEADLESS PARA FASTAPI / FLUTTER (v3.0.0)
# =============================================================================
import io
import contextlib

_DILUCION_DEF_IV = {
    'Propofol': 10000.0,
    'Remifentanilo': 20.0,
    'Fentanilo': 10.0,
    'Ketamina': 1000.0,
}

_UNIDAD_DEF_IV = {
    'Propofol': 'ml/h',
    'Remifentanilo': 'ml/h',
    'Fentanilo': 'ml/h',
    'Ketamina': 'ml/h',
}

_LIMITES_CARGA_DEF = {
    'Propofol': 40.0,        # mg/kg/h
    'Remifentanilo': 0.8,    # ug/kg/min
    'Fentanilo': 30.0,       # ug/kg/h
    'Ketamina': 15.0,        # mg/kg/h
}


def construir_pk_farmaco(
    farmaco: str,
    modelo_pk: str,
    ke0_tpeak: str,
    pac: Paciente,
    fr_rpm: float = 12.0,
    vt_ml: float = 500.0,
    fgf_ind: float = 8.0,
    fgf_mant: float = 2.0,
    fgf_auto: bool = True,
):
    """Construye ModeloPK (IV) o ModeloGasPK (inhalatorio) con las llaves canónicas de Jupyter."""
    if es_inhalatorio(farmaco):
        ke0_val = resolver_ke0_sevo(ke0_tpeak)
        es_pbpk = 'PBPK' in str(modelo_pk or '')
        return ModeloGasPK(
            farmaco=farmaco,
            paciente=pac,
            es_pbpk=es_pbpk,
            ke0=float(ke0_val),
            fgf_lmin=float(fgf_mant),
            fr_rpm=float(fr_rpm),
            tv_ml=float(vt_ml),
            nombre=farmaco,
            fgf_ind_lmin=float(fgf_ind),
            fgf_auto=bool(fgf_auto),
        )
    k10, k12, k21, k13, k31, ke0, V1, V2, V3 = get_pk_params(
        farmaco, modelo_pk, ke0_tpeak, pac.peso, pac.talla, pac.sexo, pac.edad
    )
    return ModeloPK(
        nombre=farmaco,
        v1=float(V1),
        k10=float(k10), k12=float(k12), k21=float(k21),
        k13=float(k13), k31=float(k31), ke0=float(ke0),
    )


def calcular_dosis_acum_clin(
    t_arr: np.ndarray,
    inf_clin: List[Tuple[float, float, float]],
    farmaco: str,
    unidad: str,
    peso: float,
    dilucion_ug_ml: float,
) -> Dict[str, Any]:
    """Integra analíticamente la dosis acumulada en mg y mL desde escalones clínicos (t0, t1, val_clin)."""
    t = np.asarray(t_arr, dtype=float)
    cum_abs = np.zeros_like(t, dtype=float)
    fac = float(_factor_unidad_iv(farmaco, unidad, peso, dilucion_ug_ml)[0])
    for seg in (inf_clin or []):
        t0, t1, val = float(seg[0]), float(seg[1]), float(seg[2])
        r_abs = val / max(fac, 1e-12)
        if t1 > t0 and r_abs > 0.0:
            cum_abs += r_abs * np.clip(t - t0, 0.0, t1 - t0)
    if farmaco == 'Propofol':
        cum_mg = cum_abs
        cum_ml = cum_mg / max(float(dilucion_ug_ml) / 1000.0, 1e-9)
    else:
        cum_mg = cum_abs / 1000.0
        cum_ml = cum_abs / max(float(dilucion_ug_ml), 1e-9)
    return {
        'dosis_acum_mg': cum_mg,
        'dosis_acum_ml': cum_ml,
        'dosis_total_mg': round(float(cum_mg[-1]), 4) if len(cum_mg) else 0.0,
        'dosis_total_ml': round(float(cum_ml[-1]), 4) if len(cum_ml) else 0.0,
    }


def _serializar_infusiones_clin(
    inf_clin: List[Tuple],
    farmaco: str,
    unidad: str,
    peso: float,
    dilucion_ug_ml: float,
    pk_obj=None,
) -> List[Dict[str, Any]]:
    """Convierte escalones clínicos (IV o Gas) a lista JSON limpia para Flutter."""
    out = []
    if es_inhalatorio(farmaco):
        for seg in (inf_clin or []):
            t0, t1, dial = float(seg[0]), float(seg[1]), float(seg[2])
            fgf_val = float(seg[3]) if len(seg) > 3 else (
                float(pk_obj.fgf_en_tiempo(0.5 * (t0 + t1))) if pk_obj is not None and hasattr(pk_obj, 'fgf_en_tiempo') else None
            )
            out.append({
                'ini_min': round(t0, 4),
                'fin_min': round(t1, 4),
                'dial_pct': round(dial, 2),
                'fgf_lmin': round(fgf_val, 2) if fgf_val is not None else None,
                'valor': round(dial, 2),
                'unidad': '%',
            })
        return out
    fac = float(_factor_unidad_iv(farmaco, unidad, peso, dilucion_ug_ml)[0])
    fac_mlh = float(_factor_unidad_iv(farmaco, 'ml/h', peso, dilucion_ug_ml)[0])
    for seg in (inf_clin or []):
        t0, t1, val = float(seg[0]), float(seg[1]), float(seg[2])
        r_abs = val / max(fac, 1e-12)
        out.append({
            'ini_min': round(t0, 4),
            'fin_min': round(t1, 4),
            'valor': round(val, 3),
            'unidad': unidad,
            'tasa_ml_h': round(r_abs * fac_mlh, 2),
            'tasa_abs': round(r_abs, 6),
        })
    return out


def obtener_catalogo_itci() -> Dict[str, Any]:
    """Devuelve metadatos completos de los 9 pares 2F, 3 tripletes 3F y estrategias STOP para /catalogo."""
    pares_out = {}
    for (fx, fy), cfg in PAREJAS_OBJETIVO_IV.items():
        clave_par = f"{fx} + {fy}"
        tit = cfg.get('titulado_desp')
        ce_cfg = _CE_EXTUB_CFG.get(tit) if tit else None
        pares_out[clave_par] = {
            'fx': fx,
            'fy': fy,
            'etiqueta_balance': cfg.get('etiqueta_balance', ''),
            'modelos_induccion': list(cfg['modelos_ind'].keys()),
            'modelos_mantenimiento': list(cfg['modelos_mant'].keys()),
            'modelos_despertar': list(cfg.get('modelos_desp', [])),
            'estrategias_stop': list(cfg.get('estrategias_desp', [])),
            'farmaco_titulado_stop': tit,
            'ce_extub_config': {
                'etiqueta': ce_cfg[0],
                'min': ce_cfg[1],
                'max': ce_cfg[2],
                'paso': ce_cfg[3],
                'default': ce_cfg[4],
            } if ce_cfg else None,
            'es_indice': bool(cfg.get('es_indice', False)),
            'meta_default': float(cfg.get('meta_def', 95.0)),
            'meta_min': float(cfg.get('meta_min', 50.0)),
            'meta_max': float(cfg.get('meta_max', 99.0)),
            'peeg_modo': cfg.get('peeg_modo'),
        }

    tripletes_out = {}
    for clave_t, cfg in TRIPLETES_OBJETIVO.items():
        nombre_t = " + ".join(clave_t)
        modelos_dict = cfg.get('modelos', {})
        tripletes_out[nombre_t] = {
            'farmacos': list(clave_t),
            'label': cfg.get('label', nombre_t),
            'modelos': list(modelos_dict.keys()),
            'default_ind': cfg.get('default_ind'),
            'default_mant': cfg.get('default_mant'),
            'modelos_despertar': list(cfg.get('modelos_desp', [])),
            'default_desp': cfg.get('default_desp'),
            'estrategias_stop': ['Suspender los 3 fármacos'],
            'peeg_modo': cfg.get('peeg_modo'),
        }

    return {
        'pares_2f': pares_out,
        'tripletes_3f': tripletes_out,
        'unidades_iv_default': dict(_UNIDAD_DEF_IV),
        'diluciones_iv_default': dict(_DILUCION_DEF_IV),
    }


def _resolver_par_2f(fx: str, fy: str) -> Tuple[Tuple[str, str], Dict[str, Any]]:
    if (fx, fy) in PAREJAS_OBJETIVO_IV:
        return (fx, fy), PAREJAS_OBJETIVO_IV[(fx, fy)]
    if (fy, fx) in PAREJAS_OBJETIVO_IV:
        return (fy, fx), PAREJAS_OBJETIVO_IV[(fy, fx)]
    raise ValueError(f"Par 2F no soportado en iTCI: {fx} + {fy}")


def _resolver_triplete_3f(farmacos: List[str]) -> Tuple[Tuple[str, str, str], Dict[str, Any]]:
    s = set(farmacos)
    for k, cfg in TRIPLETES_OBJETIVO.items():
        if set(k) == s:
            return k, cfg
    raise ValueError(f"Triplete 3F no soportado en iTCI: {farmacos}")


def _norm_target_sup(sup, val: float) -> float:
    v = float(val)
    if not bool(getattr(sup, 'es_indice', False)) and v > 1.0:
        return v / 100.0
    return v

def _capturar_esquema(fn, *args, **kwargs) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args, **kwargs)
    return buf.getvalue().strip()


def _serializar_educcion(ed: Optional[Dict[str, Any]], t_stop: float, estrategia: str, modelo_desp: Optional[str]) -> Optional[Dict[str, Any]]:
    if not isinstance(ed, dict):
        return None
    out = {
        't_stop_min': round(float(t_stop), 3),
        'estrategia': ed.get('estrategia', estrategia),
        'farmaco_titulado': ed.get('farmaco_titulado'),
        'titulado_eje': ed.get('titulado_eje'),
        't_pausa_titulado_min': round(float(ed['t_pausa_r']), 3) if ed.get('t_pausa_r') is not None else None,
        'tasa_titulado_mant': round(float(ed['tasa_r_extub']), 4) if ed.get('tasa_r_extub') is not None else None,
        'modelo_despertar': ed.get('modelo', modelo_desp),
        't_despertar_50_min': round(float(ed['t_desp_50']), 3) if ed.get('t_desp_50') is not None else None,
        't_despertar_80_min': round(float(ed['t_desp_80']), 3) if ed.get('t_desp_80') is not None else None,
        'tiempo_washout_abs': clean_arr(ed['t_abs']) if ed.get('t_abs') is not None else [],
        'tiempo_washout_rel': clean_arr(ed['t_rel']) if ed.get('t_rel') is not None else [],
        'prob_despertar': clean_arr(ed['p_ror']) if ed.get('p_ror') is not None else [],
        'efecto_washout': clean_arr(ed['p_ef']) if ed.get('p_ef') is not None else [],
    }
    for k_src, k_dst in [
        ('ce_p', 'ce_x_washout'), ('ce_r', 'ce_y_washout'),
        ('cp_p', 'cp_x_washout'), ('cp_r', 'cp_y_washout'),
        ('ce_x', 'ce_x_washout'), ('ce_y', 'ce_y_washout'), ('ce_z', 'ce_z_washout'),
        ('cp_x', 'cp_x_washout'), ('cp_y', 'cp_y_washout'), ('cp_z', 'cp_z_washout'),
    ]:
        if ed.get(k_src) is not None:
            out[k_dst] = clean_arr(ed[k_src])
    return out


def simular_itci_2f_api(
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    farmaco_x: str,
    farmaco_y: str,
    cfg_x: Dict[str, Any],
    cfg_y: Dict[str, Any],
    modo_objetivo: str = 'efecto',
    modelo_ind: Optional[str] = None,
    meta_ind: float = 95.0,
    balance_y_pct: float = 50.0,
    ce_obj_x: Optional[float] = None,
    ce_obj_y: Optional[float] = None,
    t_objetivo_min: Optional[float] = None,
    opt_coagente: bool = True,
    mantener_efecto_transicion: bool = False,
    usar_mant: bool = False,
    modelo_mant: Optional[str] = None,
    meta_mant: float = 50.0,
    balance_mant_pct: float = 50.0,
    ce_mant_x: Optional[float] = None,
    ce_mant_y: Optional[float] = None,
    t_inicio_mant: float = 15.0,
    t_transicion_mant: float = 5.0,
    usar_educcion: bool = False,
    t_educcion_min: float = 60.0,
    modelo_desp: Optional[str] = None,
    estrategia_stop: Optional[str] = None,
    ce_extub_titulado: Optional[float] = None,
    dial_educ: float = 0.0,
    fgf_educ: float = 12.0,
    horizonte_min: float = 60.0,
    t_consulta_min: Optional[float] = None,
) -> Dict[str, Any]:
    """Ejecuta el motor iTCI 2F (Objetivo de Efecto o de Concentración) con las 3 fases y dosis acumulada."""
    (fx, fy), par_cfg = _resolver_par_2f(farmaco_x, farmaco_y)
    if (farmaco_x, farmaco_y) != (fx, fy):
        cfg_x, cfg_y = cfg_y, cfg_x
        ce_obj_x, ce_obj_y = ce_obj_y, ce_obj_x
        ce_mant_x, ce_mant_y = ce_mant_y, ce_mant_x

    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))
    all_sups_2f = {**par_cfg['modelos_ind'], **par_cfg['modelos_mant']}
    mod_ind_key = modelo_ind if modelo_ind in all_sups_2f else next(iter(par_cfg['modelos_ind'].keys()))
    sup_ind = all_sups_2f[mod_ind_key]
    mod_mant_key = modelo_mant if modelo_mant in par_cfg['modelos_mant'] else next(iter(par_cfg['modelos_mant'].keys()))

    pk_x = construir_pk_farmaco(
        fx, cfg_x.get('modelo_pk', ''), cfg_x.get('ke0_tpeak', ''), pac,
        fr_rpm=float(cfg_x.get('fr_rpm', 12.0)), vt_ml=float(cfg_x.get('vt_ml', 500.0)),
        fgf_ind=float(cfg_x.get('fgf_ind', 8.0)), fgf_mant=float(cfg_x.get('fgf_mant', 2.0)),
    )
    pk_y = construir_pk_farmaco(
        fy, cfg_y.get('modelo_pk', ''), cfg_y.get('ke0_tpeak', ''), pac,
        fr_rpm=float(cfg_y.get('fr_rpm', 12.0)), vt_ml=float(cfg_y.get('vt_ml', 500.0)),
        fgf_ind=float(cfg_y.get('fgf_ind', 8.0)), fgf_mant=float(cfg_y.get('fgf_mant', 2.0)),
    )

    dil_x = float(cfg_x.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fx, 10000.0)))
    dil_y = float(cfg_y.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fy, 20.0)))
    uni_x = str(cfg_x.get('unidad', _UNIDAD_DEF_IV.get(fx, 'ml/h')))
    uni_y = str(cfg_y.get('unidad', _UNIDAD_DEF_IV.get(fy, 'ml/h')))
    st_x = float(cfg_x.get('sobretiro_cp_pct', 50.0))
    st_y = float(cfg_y.get('sobretiro_cp_pct', 50.0))
    max_tx = float(cfg_x.get('max_tasa', _LIMITES_CARGA_DEF.get(fx, 100.0)))
    max_ty = float(cfg_y.get('max_tasa', _LIMITES_CARGA_DEF.get(fy, 1.0)))
    flujo_x = float(cfg_x.get('flujo_max_ml_h', 1200.0))
    flujo_y = float(cfg_y.get('flujo_max_ml_h', 1200.0))

    modo_itci = 'concentracion' if modo_objetivo == 'concentracion' else 'efecto'
    cfg_pre = ConfigPlan(
        p_target=_norm_target_sup(sup_ind, meta_ind),
        t_llegada_min=float(t_objetivo_min or 5.0),
        pct_opioide=float(balance_y_pct),
        unidad_prop=uni_x, unidad_remi=uni_y,
        sobretiro_cp_pct=st_x, sobretiro_cp_pct_prop=st_x, sobretiro_cp_pct_remi=st_y,
        max_tasa_prop_mg_kg_h=max_tx, max_tasa_remi_ug_kg_min=max_ty,
        flujo_max_ml_h_prop=flujo_x, flujo_max_ml_h_remi=flujo_y,
        fase2_activa=bool(usar_mant),
        t_fase2_min=float(t_inicio_mant),
        t_llegada_f2_min=float(t_transicion_mant),
        sup_fase2_nombre=mod_mant_key,
        p_target_fase2=_norm_target_sup(par_cfg['modelos_mant'][mod_mant_key], meta_mant),
        pct_opioide_fase2=float(balance_mant_pct),
        farmaco_x=fx, farmaco_y=fy,
        modo_itci=modo_itci,
        ce_x_obj_manual=float(ce_obj_x) if ce_obj_x is not None else 0.0,
        ce_y_obj_manual=float(ce_obj_y) if ce_obj_y is not None else 0.0,
        ce_x_obj2_manual=float(ce_mant_x) if ce_mant_x is not None else 0.0,
        ce_y_obj2_manual=float(ce_mant_y) if ce_mant_y is not None else 0.0,
        relevo_dinamico=bool(opt_coagente),
        relevo_dinamico_f2=bool(opt_coagente),
        transicion_isobola_f2=bool(mantener_efecto_transicion),
    )

    # Isobolograma factible + puntos sugeridos
    isobola_data, puntos_sug = {}, {}
    try:
        if modo_itci == 'concentracion' and ce_obj_x is not None and ce_obj_y is not None:
            cfg_pre.p_target = float(sup_ind.probabilidad(float(ce_obj_x), float(ce_obj_y)))
        y_grid, x_iso, pts = obtener_isobola_factible(pac, sup_ind, cfg_pre, pk_prop_custom=pk_x, pk_remi_custom=pk_y)
        isobola_data = {'y_grid': clean_arr(y_grid), 'x_iso': clean_arr(x_iso)}
        puntos_sug = {
            k: {'ce_x': round(float(v[0]), 4), 'ce_y': round(float(v[1]), 4), 'pct': round(float(v[2]), 2)}
            for k, v in pts.items()
        }
    except ValueError:
        if modo_itci != 'concentracion':
            raise

    # Resolver plan inicial para obtener objetivos exactos y calcular t_mín / t_ópt
    res_init = resolver_objetivo_interaccion(
        pac, sup_ind, cfg_pre, dt=0.1,
        pk_prop_custom=pk_x, pk_remi_custom=pk_y,
        dil_prop_ug_ml=dil_x, dil_remi_ug_ml=dil_y,
    )

    # Calcular t_mín y t_ópt con el mismo criterio unificado de Jupyter (peso 0.65)
    def _spec_item(fn, pk_o, c_obj, st_p, max_t, flujo_m, dil_v, uni_v):
        es_g = es_inhalatorio(fn)
        max_val = float(INHAL_PBPK_CONSTANTES.get(fn, SEVO_PBPK_CONSTANTES)['dial_max_pct']) if es_g else float(max_t)
        return {
            'nombre': fn,
            'pk': pk_o,
            'peso': float(pac.peso),
            'c_obj': float(c_obj),
            'cfg_d': {
                'max_tasa': max_val,
                'flujo_max': float(flujo_m),
                'dil': float(dil_v),
                'sobretiro': float(st_p),
                'unidad': str(uni_v),
            },
        }

    items_t = [
        _spec_item(fx, pk_x, res_init.ce_prop_obj, st_x, max_tx, flujo_x, dil_x, uni_x),
        _spec_item(fy, pk_y, res_init.ce_remi_obj, st_y, max_ty, flujo_y, dil_y, uni_y),
    ]
    t_min_val, motivo_tmin, _ = _calcular_t_min_alcanzable_multi(items_t)
    t_opt_val, err_opt = _calcular_t_opt_estable_multi(items_t, t_min_val)

    if t_objetivo_min is None or float(t_objetivo_min) < float(t_min_val):
        t_obj_eff = float(t_opt_val) if t_objetivo_min is None else float(t_min_val)
        cfg_pre.t_llegada_min = t_obj_eff
        res = resolver_objetivo_interaccion(
            pac, sup_ind, cfg_pre, dt=0.1,
            pk_prop_custom=pk_x, pk_remi_custom=pk_y,
            dil_prop_ug_ml=dil_x, dil_remi_ug_ml=dil_y,
        )
    else:
        t_obj_eff = float(t_objetivo_min)
        res = res_init

    t_h = float(horizonte_min)
    mask_h = res.t <= t_h + 1e-6
    t_out = res.t[mask_h]
    cp_x_out, ce_x_out = res.cp_prop[mask_h], res.ce_prop[mask_h]
    cp_y_out, ce_y_out = res.cp_remi[mask_h], res.ce_remi[mask_h]
    eff_out = res.prob_efecto[mask_h]

    inf_x_h = filtrar_infusiones_hasta(res.inf_prop_clin, t_h)
    inf_y_h = filtrar_infusiones_hasta(res.inf_remi_clin, t_h)

    dos_x = None if es_inhalatorio(fx) else calcular_dosis_acum_clin(t_out, inf_x_h, fx, uni_x, pac.peso, dil_x)
    dos_y = None if es_inhalatorio(fy) else calcular_dosis_acum_clin(t_out, inf_y_h, fy, uni_y, pac.peso, dil_y)

    # Educción opcional
    educ_json = None
    est_sel = estrategia_stop
    mod_d_sel = modelo_desp
    ce_ext_val = 2.5
    if usar_educcion:
        est_list = par_cfg.get('estrategias_desp', [])
        est_sel = estrategia_stop if estrategia_stop in est_list else (est_list[0] if est_list else 'Suspender ambos')
        tit_f = par_cfg.get('titulado_desp')
        ce_ext_def = _CE_EXTUB_CFG[tit_f][4] if tit_f in _CE_EXTUB_CFG else 2.5
        ce_ext_val = float(ce_extub_titulado) if ce_extub_titulado is not None else float(ce_ext_def)
        mod_d_list = par_cfg.get('modelos_desp', [])
        mod_d_sel = modelo_desp if modelo_desp in mod_d_list else (mod_d_list[0] if mod_d_list else 'Probabilidad de Recuperar la Conciencia (Bouillon 2004)')
        ed = calcular_despertar_en(
            pac, sup_ind, res, t_vista=float(t_educcion_min),
            modelo_despertar=mod_d_sel, estrategia=est_sel, ce_remi_extub=ce_ext_val,
            dial_lavado_gas=float(dial_educ), fgf_lavado_gas=float(fgf_educ),
        )
        educ_json = _serializar_educcion(ed, t_educcion_min, est_sel, mod_d_sel)

    consulta_out = None
    if t_consulta_min is not None:
        tc = float(np.clip(t_consulta_min, 0.0, t_h))
        consulta_out = {
            't_min': round(tc, 3),
            'farmaco_x': {
                'nombre': fx,
                'cp': round(float(np.interp(tc, t_out, cp_x_out)), 4),
                'ce': round(float(np.interp(tc, t_out, ce_x_out)), 4),
                'dosis_acum_mg': round(float(np.interp(tc, t_out, dos_x['dosis_acum_mg'])), 4) if dos_x else None,
                'dosis_acum_ml': round(float(np.interp(tc, t_out, dos_x['dosis_acum_ml'])), 4) if dos_x else None,
            },
            'farmaco_y': {
                'nombre': fy,
                'cp': round(float(np.interp(tc, t_out, cp_y_out)), 4),
                'ce': round(float(np.interp(tc, t_out, ce_y_out)), 4),
                'dosis_acum_mg': round(float(np.interp(tc, t_out, dos_y['dosis_acum_mg'])), 4) if dos_y else None,
                'dosis_acum_ml': round(float(np.interp(tc, t_out, dos_y['dosis_acum_ml'])), 4) if dos_y else None,
            },
            'efecto': round(float(np.interp(tc, t_out, eff_out)), 3),
        }

    esquema_txt = _capturar_esquema(
        imprimir_esquema_hasta, pac, sup_ind, cfg_pre, res, t_h,
        simular_despertar=bool(usar_educcion),
        t_corte=float(t_educcion_min) if usar_educcion else None,
        modelo_despertar=mod_d_sel or 'Probabilidad de Recuperar la Conciencia (Bouillon 2004)',
        estrategia_despertar=est_sel or 'Suspender ambos (Propo = 0, Remi = 0)',
        ce_remi_extub=ce_ext_val,
        dial_lavado_gas=float(dial_educ), fgf_lavado_gas=float(fgf_educ),
    )

    return {
        'par': f"{fx} + {fy}",
        'fx': fx,
        'fy': fy,
        'modo_objetivo': modo_itci,
        'modelo_induccion': mod_ind_key,
        'meta_induccion': round(float(res.p_efectivo_f1), 3),
        'ce_objetivo_x': round(float(res.ce_prop_obj), 4),
        'ce_objetivo_y': round(float(res.ce_remi_obj), 4),
        'cp_max_efectivo_x': round(float(res.ce_prop_obj) * (1.0 + max(0.0, float(st_x)) / 100.0), 4),
        'cp_max_efectivo_y': round(float(res.ce_remi_obj) * (1.0 + max(0.0, float(st_y)) / 100.0), 4),
        't_min_min': round(float(t_min_val), 2),
        'motivo_t_min': motivo_tmin,
        't_opt_min': round(float(t_opt_val), 2),
        'error_t_opt_pct': round(float(err_opt), 2) if err_opt is not None else None,
        't_objetivo_usado_min': round(float(t_obj_eff), 2),
        'isobola_factible': isobola_data,
        'puntos_sugeridos': puntos_sug,
        'tiempo': clean_arr(t_out),
        'cp_x': clean_arr(cp_x_out),
        'ce_x': clean_arr(ce_x_out),
        'cp_y': clean_arr(cp_y_out),
        'ce_y': clean_arr(ce_y_out),
        'efecto': clean_arr(eff_out),
        'infusiones_x': _serializar_infusiones_clin(inf_x_h, fx, uni_x, pac.peso, dil_x, pk_x),
        'infusiones_y': _serializar_infusiones_clin(inf_y_h, fy, uni_y, pac.peso, dil_y, pk_y),
        'dosis_acum_mg_x': clean_arr(dos_x['dosis_acum_mg']) if dos_x else None,
        'dosis_acum_ml_x': clean_arr(dos_x['dosis_acum_ml']) if dos_x else None,
        'dosis_total_mg_x': dos_x['dosis_total_mg'] if dos_x else None,
        'dosis_total_ml_x': dos_x['dosis_total_ml'] if dos_x else None,
        'dosis_acum_mg_y': clean_arr(dos_y['dosis_acum_mg']) if dos_y else None,
        'dosis_acum_ml_y': clean_arr(dos_y['dosis_acum_ml']) if dos_y else None,
        'dosis_total_mg_y': dos_y['dosis_total_mg'] if dos_y else None,
        'dosis_total_ml_y': dos_y['dosis_total_ml'] if dos_y else None,
        'educcion': educ_json,
        'consulta': consulta_out,
        'esquema_texto': esquema_txt,
    }


def simular_itci_3f_api(
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    farmacos: List[str],
    configs: Dict[str, Dict[str, Any]],
    modo_objetivo: str = 'efecto',
    modelo_ind: Optional[str] = None,
    meta_ind: float = 95.0,
    pct_opioide: float = 50.0,
    ce_fondo: Optional[float] = None,
    ce_objetivos: Optional[Dict[str, float]] = None,
    t_objetivo_min: float = 5.0,
    usar_educcion: bool = False,
    t_educcion_min: float = 60.0,
    modelo_desp: Optional[str] = None,
    dial_educ: float = 0.0,
    fgf_educ: float = 12.0,
    horizonte_min: float = 60.0,
    t_consulta_min: Optional[float] = None,
) -> Dict[str, Any]:
    """Ejecuta el motor iTCI 3F para cualquiera de los 3 tripletes canónicos con dosis acumulada."""
    clave_t, tri_cfg = _resolver_triplete_3f(farmacos)
    fx, fy, fz = clave_t
    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))

    modelos_dict = tri_cfg['modelos']
    mod_key = modelo_ind if modelo_ind in modelos_dict else tri_cfg['default_ind']
    sup_tri = modelos_dict[mod_key]

    pks, dils, unis, sts, max_ts, flujos = {}, {}, {}, {}, {}, {}
    for fn in clave_t:
        c = configs.get(fn, {})
        pks[fn] = construir_pk_farmaco(
            fn, c.get('modelo_pk', ''), c.get('ke0_tpeak', ''), pac,
            fr_rpm=float(c.get('fr_rpm', 12.0)), vt_ml=float(c.get('vt_ml', 500.0)),
            fgf_ind=float(c.get('fgf_ind', 8.0)), fgf_mant=float(c.get('fgf_mant', 2.0)),
        )
        dils[fn] = float(c.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fn, 10000.0)))
        unis[fn] = str(c.get('unidad', _UNIDAD_DEF_IV.get(fn, 'ml/h')))
        sts[fn] = float(c.get('sobretiro_cp_pct', 50.0))
        max_ts[fn] = float(c.get('max_tasa', _LIMITES_CARGA_DEF.get(fn, 100.0)))
        flujos[fn] = float(c.get('flujo_max_ml_h', 1200.0))

    ce_obj = dict(ce_objetivos or {})
    modo_itci = 'concentracion' if modo_objetivo == 'concentracion' else 'efecto'
    cfg_t = ConfigPlanTriple(
        farmaco_x=fx, farmaco_y=fy, farmaco_z=fz,
        modo_itci=modo_itci,
        p_target=_norm_target_sup(sup_tri, meta_ind),
        t_llegada_min=float(t_objetivo_min),
        pct_opioide=float(pct_opioide),
        ce_z_obj=float(ce_fondo if ce_fondo is not None else (tri_cfg['ce_z_def'][0] if isinstance(tri_cfg['ce_z_def'], (tuple, list)) else tri_cfg['ce_z_def'])),
        ce_x_obj_manual=float(ce_obj.get(fx, (tri_cfg['ce_x_def'][0] if isinstance(tri_cfg['ce_x_def'], (tuple, list)) else tri_cfg['ce_x_def']))),
        ce_y_obj_manual=float(ce_obj.get(fy, (tri_cfg['ce_y_def'][0] if isinstance(tri_cfg['ce_y_def'], (tuple, list)) else tri_cfg['ce_y_def']))),
        ce_z_obj_manual=float(ce_obj.get(fz, (tri_cfg['ce_z_def'][0] if isinstance(tri_cfg['ce_z_def'], (tuple, list)) else tri_cfg['ce_z_def']))),
        sobretiro_x=sts[fx], sobretiro_y=sts[fy], sobretiro_z=sts[fz],
        max_tasa_x=max_ts[fx], max_tasa_y=max_ts[fy], max_tasa_z=max_ts[fz],
        flujo_max_ml_h_x=flujos[fx], flujo_max_ml_h_y=flujos[fy], flujo_max_ml_h_z=flujos[fz],
        unidad_x=unis[fx], unidad_y=unis[fy], unidad_z=unis[fz],
    )
    res_t = resolver_objetivo_triple(
        pac, sup_tri, cfg_t, dt=0.1,
        pk_x_custom=pks[fx], pk_y_custom=pks[fy], pk_z_custom=pks[fz],
        dil_x_ug_ml=dils[fx], dil_y_ug_ml=dils[fy], dil_z_ug_ml=dils[fz],
    )

    t_h = float(horizonte_min)
    mask_h = res_t.t <= t_h + 1e-6
    t_out = res_t.t[mask_h]
    eff_out = res_t.prob_efecto[mask_h]

    triples_data = [
        (fx, res_t.cp_x[mask_h], res_t.ce_x[mask_h], res_t.ce_x_obj, res_t.inf_x_clin, pks[fx]),
        (fy, res_t.cp_y[mask_h], res_t.ce_y[mask_h], res_t.ce_y_obj, res_t.inf_y_clin, pks[fy]),
        (fz, res_t.cp_z[mask_h], res_t.ce_z[mask_h], res_t.ce_z_obj, res_t.inf_z_clin, pks[fz]),
    ]
    farmacos_out = {}
    dosis_map = {}
    for fn, cp_a, ce_a, c_obj, inf_c, pk_o in triples_data:
        inf_h = filtrar_infusiones_hasta(inf_c, t_h)
        dos = None if es_inhalatorio(fn) else calcular_dosis_acum_clin(t_out, inf_h, fn, unis[fn], pac.peso, dils[fn])
        dosis_map[fn] = (cp_a, ce_a, dos)
        farmacos_out[fn] = {
            'cp': clean_arr(cp_a),
            'ce': clean_arr(ce_a),
            'ce_objetivo': round(float(c_obj), 4),
            'cp_max_efectivo': round(float(c_obj) * (1.0 + max(0.0, float(sts[fn])) / 100.0), 4),
            'infusiones': _serializar_infusiones_clin(inf_h, fn, unis[fn], pac.peso, dils[fn], pk_o),
            'dosis_acum_mg': clean_arr(dos['dosis_acum_mg']) if dos else None,
            'dosis_acum_ml': clean_arr(dos['dosis_acum_ml']) if dos else None,
            'dosis_total_mg': dos['dosis_total_mg'] if dos else None,
            'dosis_total_ml': dos['dosis_total_ml'] if dos else None,
        }

    educ_json = None
    mod_d_sel = modelo_desp if modelo_desp in tri_cfg.get('modelos_desp', []) else tri_cfg.get('default_desp')
    if usar_educcion and mod_d_sel:
        ed = calcular_despertar_triple(
            pac, sup_tri, res_t, t_corte=float(t_educcion_min),
            modelo_despertar=mod_d_sel,
            dial_lavado_gas=float(dial_educ), fgf_lavado_gas=float(fgf_educ),
        )
        educ_json = _serializar_educcion(ed, t_educcion_min, 'Suspender los 3 fármacos', mod_d_sel)

    consulta_out = None
    if t_consulta_min is not None:
        tc = float(np.clip(t_consulta_min, 0.0, t_h))
        consulta_out = {
            't_min': round(tc, 3),
            'efecto': round(float(np.interp(tc, t_out, eff_out)), 3),
            'farmacos': {
                fn: {
                    'cp': round(float(np.interp(tc, t_out, cp_a)), 4),
                    'ce': round(float(np.interp(tc, t_out, ce_a)), 4),
                    'dosis_acum_mg': round(float(np.interp(tc, t_out, dos['dosis_acum_mg'])), 4) if dos else None,
                    'dosis_acum_ml': round(float(np.interp(tc, t_out, dos['dosis_acum_ml'])), 4) if dos else None,
                }
                for fn, (cp_a, ce_a, dos) in dosis_map.items()
            },
        }

    esquema_txt = _capturar_esquema(
        imprimir_esquema_triple, pac, sup_tri, cfg_t, res_t, t_vista=t_h,
        simular_despertar=bool(usar_educcion),
        t_corte=float(t_educcion_min) if usar_educcion else None,
        modelo_despertar=mod_d_sel,
        dial_lavado_gas=float(dial_educ), fgf_lavado_gas=float(fgf_educ),
    )

    return {
        'triplete': " + ".join(clave_t),
        'farmacos': list(clave_t),
        'modo_objetivo': modo_itci,
        'modelo_induccion': mod_key,
        'meta_induccion': round(float(res_t.p_efectivo_f1), 3),
        't_objetivo_min': round(float(t_objetivo_min), 2),
        'tiempo': clean_arr(t_out),
        'efecto': clean_arr(eff_out),
        'resultados_farmacos': farmacos_out,
        'educcion': educ_json,
        'consulta': consulta_out,
        'esquema_texto': esquema_txt,
    }


def simular_itci_stop_api(
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    farmacos: List[str],
    configs: Dict[str, Dict[str, Any]],
    t_stop_min: float,
    infusiones_previas: Dict[str, List[Tuple[float, float, float]]],
    modelo_ind: Optional[str] = None,
    modelo_desp: Optional[str] = None,
    estrategia_stop: Optional[str] = None,
    ce_extub_titulado: Optional[float] = None,
    dial_educ: float = 0.0,
    fgf_educ: float = 12.0,
) -> Dict[str, Any]:
    """Calcula el lavado / titulación post-STOP a partir de infusiones previas (en unidades clínicas) para 2F o 3F."""
    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))
    t_s = max(0.5, float(t_stop_min))

    if len(farmacos) == 2:
        (fx, fy), par_cfg = _resolver_par_2f(farmacos[0], farmacos[1])
        all_sups_stop = {**par_cfg['modelos_ind'], **par_cfg['modelos_mant']}
        mod_k = modelo_ind if modelo_ind in all_sups_stop else next(iter(par_cfg['modelos_ind'].keys()))
        sup_ind = all_sups_stop[mod_k]
        cx, cy = configs.get(fx, {}), configs.get(fy, {})
        pk_x = construir_pk_farmaco(
            fx, cx.get('modelo_pk', ''), cx.get('ke0_tpeak', ''), pac,
            fr_rpm=float(cx.get('fr_rpm', 12.0)), vt_ml=float(cx.get('vt_ml', 500.0)),
            fgf_ind=float(cx.get('fgf_ind', 8.0)), fgf_mant=float(cx.get('fgf_mant', 2.0)),
        )
        pk_y = construir_pk_farmaco(
            fy, cy.get('modelo_pk', ''), cy.get('ke0_tpeak', ''), pac,
            fr_rpm=float(cy.get('fr_rpm', 12.0)), vt_ml=float(cy.get('vt_ml', 500.0)),
            fgf_ind=float(cy.get('fgf_ind', 8.0)), fgf_mant=float(cy.get('fgf_mant', 2.0)),
        )
        dil_x = float(cx.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fx, 10000.0)))
        dil_y = float(cy.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fy, 20.0)))
        uni_x = str(cx.get('unidad', _UNIDAD_DEF_IV.get(fx, 'ml/h')))
        uni_y = str(cy.get('unidad', _UNIDAD_DEF_IV.get(fy, 'ml/h')))

        inf_x_clin = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas.get(fx, [])]
        inf_y_clin = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas.get(fy, [])]
        fac_x = 1.0 if es_inhalatorio(fx) else float(_factor_unidad_iv(fx, uni_x, pac.peso, dil_x)[0])
        fac_y = 1.0 if es_inhalatorio(fy) else float(_factor_unidad_iv(fy, uni_y, pac.peso, dil_y)[0])
        inf_x_abs = [(a, b, v / max(fac_x, 1e-12)) for a, b, v in inf_x_clin]
        inf_y_abs = [(a, b, v / max(fac_y, 1e-12)) for a, b, v in inf_y_clin]

        t_pre = np.linspace(0.0, t_s, max(20, int(round(t_s * 10)) + 1))
        cp_x, ce_x, x_x = pk_x.simular_con_estados(t_pre, inf_x_abs)
        cp_y, ce_y, x_y = pk_y.simular_con_estados(t_pre, inf_y_abs)

        res_dummy = ResultadoPlan(
            ce_prop_obj=float(ce_x[-1]), ce_remi_obj=float(ce_y[-1]),
            pct_opioide_usado=50.0, puntos_sugeridos={},
            inf_prop_clin=inf_x_clin, inf_remi_clin=inf_y_clin,
            unidad_prop=uni_x, unidad_remi=uni_y,
            t=t_pre, cp_prop=cp_x, ce_prop=ce_x, cp_remi=cp_y, ce_remi=ce_y,
            prob_efecto=sup_ind.probabilidad(ce_x, ce_y), x_prop=x_x, x_remi=x_y,
            pk_prop=pk_x, pk_remi=pk_y, farmaco_x=fx, farmaco_y=fy,
        )
        est_list = par_cfg.get('estrategias_desp', [])
        est_sel = estrategia_stop if estrategia_stop in est_list else (est_list[0] if est_list else 'Suspender ambos')
        tit_f = par_cfg.get('titulado_desp')
        ce_ext_def = _CE_EXTUB_CFG[tit_f][4] if tit_f in _CE_EXTUB_CFG else 2.5
        ce_ext_val = float(ce_extub_titulado) if ce_extub_titulado is not None else float(ce_ext_def)
        mod_d_list = par_cfg.get('modelos_desp', [])
        mod_d_sel = modelo_desp if modelo_desp in mod_d_list else (mod_d_list[0] if mod_d_list else 'Probabilidad de Recuperar la Conciencia (Bouillon 2004)')
        ed = calcular_despertar_en(
            pac, sup_ind, res_dummy, t_vista=t_s,
            modelo_despertar=mod_d_sel, estrategia=est_sel, ce_remi_extub=ce_ext_val,
            dial_lavado_gas=float(dial_educ), fgf_lavado_gas=float(fgf_educ),
        )
        dos_x = None if es_inhalatorio(fx) else calcular_dosis_acum_clin(t_pre, filtrar_infusiones_hasta(inf_x_clin, t_s), fx, uni_x, pac.peso, dil_x)
        dos_y = None if es_inhalatorio(fy) else calcular_dosis_acum_clin(t_pre, filtrar_infusiones_hasta(inf_y_clin, t_s), fy, uni_y, pac.peso, dil_y)
        return {
            'tipo': '2f',
            'par': f"{fx} + {fy}",
            't_stop_min': round(t_s, 3),
            'estrategia': est_sel,
            'farmaco_titulado': tit_f,
            'estado_en_stop': {
                fx: {'cp': round(float(cp_x[-1]), 4), 'ce': round(float(ce_x[-1]), 4),
                     'dosis_acum_mg': dos_x['dosis_total_mg'] if dos_x else None,
                     'dosis_acum_ml': dos_x['dosis_total_ml'] if dos_x else None},
                fy: {'cp': round(float(cp_y[-1]), 4), 'ce': round(float(ce_y[-1]), 4),
                     'dosis_acum_mg': dos_y['dosis_total_mg'] if dos_y else None,
                     'dosis_acum_ml': dos_y['dosis_total_ml'] if dos_y else None},
            },
            'educcion': _serializar_educcion(ed, t_s, est_sel, mod_d_sel),
        }

    # 3F STOP
    clave_t, tri_cfg = _resolver_triplete_3f(farmacos)
    fx, fy, fz = clave_t
    mod_k = modelo_ind if modelo_ind in tri_cfg['modelos'] else tri_cfg['default_ind']
    sup_tri = tri_cfg['modelos'][mod_k]
    pks, cps, ces, xs, infs_c, infs_a, unis, dils = {}, {}, {}, {}, {}, {}, {}, {}
    estado_stop = {}
    t_pre = None
    for fn in clave_t:
        c = configs.get(fn, {})
        pk = construir_pk_farmaco(
            fn, c.get('modelo_pk', ''), c.get('ke0_tpeak', ''), pac,
            fr_rpm=float(c.get('fr_rpm', 12.0)), vt_ml=float(c.get('vt_ml', 500.0)),
            fgf_ind=float(c.get('fgf_ind', 8.0)), fgf_mant=float(c.get('fgf_mant', 2.0)),
        )
        dil = float(c.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fn, 10000.0)))
        uni = str(c.get('unidad', _UNIDAD_DEF_IV.get(fn, 'ml/h')))
        ic = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas.get(fn, [])]
        fac = 1.0 if es_inhalatorio(fn) else float(_factor_unidad_iv(fn, uni, pac.peso, dil)[0])
        ia = [(a, b, v / max(fac, 1e-12)) for a, b, v in ic]
        t_pre = np.linspace(0.0, t_s, max(20, int(round(t_s * 10)) + 1))
        cp_f, ce_f, x_f = pk.simular_con_estados(t_pre, ia)
        dos = None if es_inhalatorio(fn) else calcular_dosis_acum_clin(t_pre, filtrar_infusiones_hasta(ic, t_s), fn, uni, pac.peso, dil)
        pks[fn], cps[fn], ces[fn], xs[fn], infs_c[fn], infs_a[fn], unis[fn], dils[fn] = pk, cp_f, ce_f, x_f, ic, ia, uni, dil
        estado_stop[fn] = {
            'cp': round(float(cp_f[-1]), 4),
            'ce': round(float(ce_f[-1]), 4),
            'dosis_acum_mg': dos['dosis_total_mg'] if dos else None,
            'dosis_acum_ml': dos['dosis_total_ml'] if dos else None,
        }
    res_t = ResultadoPlanTriple(
        farmaco_x=fx, farmaco_y=fy, farmaco_z=fz,
        pk_x=pks[fx], pk_y=pks[fy], pk_z=pks[fz],
        ce_x_obj=float(ces[fx][-1]), ce_y_obj=float(ces[fy][-1]), ce_z_obj=float(ces[fz][-1]),
        t=t_pre, cp_x=cps[fx], ce_x=ces[fx], cp_y=cps[fy], ce_y=ces[fy], cp_z=cps[fz], ce_z=ces[fz],
        x_x=xs[fx], x_y=xs[fy], x_z=xs[fz],
        prob_efecto=sup_tri.evaluar(ces[fx], ces[fy], ces[fz]),
        inf_x_abs=infs_a[fx], inf_x_clin=infs_c[fx],
        inf_y_abs=infs_a[fy], inf_y_clin=infs_c[fy],
        inf_z_abs=infs_a[fz], inf_z_clin=infs_c[fz],
        sugeridos_corte={}, unidad_x=unis[fx], unidad_y=unis[fy], unidad_z=unis[fz],
    )
    mod_d_sel = modelo_desp if modelo_desp in tri_cfg.get('modelos_desp', []) else tri_cfg.get('default_desp')
    ed = calcular_despertar_triple(
        pac, sup_tri, res_t, t_corte=t_s, modelo_despertar=mod_d_sel,
        dial_lavado_gas=float(dial_educ), fgf_lavado_gas=float(fgf_educ),
    )
    return {
        'tipo': '3f',
        'triplete': " + ".join(clave_t),
        't_stop_min': round(t_s, 3),
        'estrategia': 'Suspender los 3 fármacos',
        'estado_en_stop': estado_stop,
        'educcion': _serializar_educcion(ed, t_s, 'Suspender los 3 fármacos', mod_d_sel),
    }


def replanificar_itci_dinamico_api(
    peso: float,
    altura: float,
    sexo: str,
    edad: float,
    farmacos: List[str],
    configs: Dict[str, Dict[str, Any]],
    t_actual_min: float,
    infusiones_previas: Dict[str, List[Tuple[float, float, float]]],
    modo_objetivo: str = 'efecto',
    modelo_nuevo: Optional[str] = None,
    meta_nueva: float = 95.0,
    balance_y_pct: float = 50.0,
    ce_nuevos: Optional[Dict[str, float]] = None,
    t_transicion_min: float = 5.0,
    retraso_aplicacion_s: float = 10.0,
    opt_coagente: bool = True,
    mantener_efecto_transicion: bool = False,
    horizonte_min: float = 60.0,
) -> Dict[str, Any]:
    """Replanifica iTCI 2F o 3F en vivo a t_ef = t_actual + retraso_aplicacion_s (default +10 s)."""
    pac = Paciente(edad=float(edad), peso=float(peso), talla=float(altura), sexo=str(sexo))
    t_ef = float(t_actual_min) + float(retraso_aplicacion_s) / 60.0
    t_h = max(float(horizonte_min), t_ef + 30.0)
    modo_itci = 'concentracion' if modo_objetivo == 'concentracion' else 'efecto'
    ce_new = dict(ce_nuevos or {})

    if len(farmacos) == 2:
        (fx, fy), par_cfg = _resolver_par_2f(farmacos[0], farmacos[1])
        all_sups = {**par_cfg['modelos_ind'], **par_cfg['modelos_mant']}
        mod_k = modelo_nuevo if modelo_nuevo in all_sups else next(iter(par_cfg['modelos_ind'].keys()))
        sup_new = all_sups[mod_k]
        cx, cy = configs.get(fx, {}), configs.get(fy, {})
        pk_x = construir_pk_farmaco(
            fx, cx.get('modelo_pk', ''), cx.get('ke0_tpeak', ''), pac,
            fr_rpm=float(cx.get('fr_rpm', 12.0)), vt_ml=float(cx.get('vt_ml', 500.0)),
            fgf_ind=float(cx.get('fgf_ind', 8.0)), fgf_mant=float(cx.get('fgf_mant', 2.0)),
        )
        pk_y = construir_pk_farmaco(
            fy, cy.get('modelo_pk', ''), cy.get('ke0_tpeak', ''), pac,
            fr_rpm=float(cy.get('fr_rpm', 12.0)), vt_ml=float(cy.get('vt_ml', 500.0)),
            fgf_ind=float(cy.get('fgf_ind', 8.0)), fgf_mant=float(cy.get('fgf_mant', 2.0)),
        )
        dil_x = float(cx.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fx, 10000.0)))
        dil_y = float(cy.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fy, 20.0)))
        uni_x = str(cx.get('unidad', _UNIDAD_DEF_IV.get(fx, 'ml/h')))
        uni_y = str(cy.get('unidad', _UNIDAD_DEF_IV.get(fy, 'ml/h')))
        st_x = float(cx.get('sobretiro_cp_pct', 50.0))
        st_y = float(cy.get('sobretiro_cp_pct', 50.0))
        max_tx = float(cx.get('max_tasa', _LIMITES_CARGA_DEF.get(fx, 100.0)))
        max_ty = float(cy.get('max_tasa', _LIMITES_CARGA_DEF.get(fy, 1.0)))
        flujo_x = float(cx.get('flujo_max_ml_h', 1200.0))
        flujo_y = float(cy.get('flujo_max_ml_h', 1200.0))

        inf_x_clin = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas.get(fx, [])]
        inf_y_clin = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas.get(fy, [])]
        fac_x = 1.0 if es_inhalatorio(fx) else float(_factor_unidad_iv(fx, uni_x, pac.peso, dil_x)[0])
        fac_y = 1.0 if es_inhalatorio(fy) else float(_factor_unidad_iv(fy, uni_y, pac.peso, dil_y)[0])
        inf_x_abs = [(a, b, v / max(fac_x, 1e-12)) for a, b, v in inf_x_clin]
        inf_y_abs = [(a, b, v / max(fac_y, 1e-12)) for a, b, v in inf_y_clin]

        t_grid = np.linspace(0.0, t_h, max(60, int(round(t_h * 10)) + 1))
        cp_x, ce_x, x_x = pk_x.simular_con_estados(t_grid, inf_x_abs)
        cp_y, ce_y, x_y = pk_y.simular_con_estados(t_grid, inf_y_abs)

        res_prev = ResultadoPlan(
            ce_prop_obj=float(ce_x[-1]), ce_remi_obj=float(ce_y[-1]),
            pct_opioide_usado=float(balance_y_pct), puntos_sugeridos={},
            inf_prop_clin=inf_x_clin, inf_remi_clin=inf_y_clin,
            unidad_prop=uni_x, unidad_remi=uni_y,
            t=t_grid, cp_prop=cp_x, ce_prop=ce_x, cp_remi=cp_y, ce_remi=ce_y,
            prob_efecto=sup_new.probabilidad(ce_x, ce_y), x_prop=x_x, x_remi=x_y,
            pk_prop=pk_x, pk_remi=pk_y, farmaco_x=fx, farmaco_y=fy, modo_itci=modo_itci,
        )
        cx_d = {'unidad': uni_x, 'dil': dil_x, 'sobretiro': st_x, 'max_tasa': max_tx, 'flujo_max': flujo_x, 'n_inf': 8}
        cy_d = {'unidad': uni_y, 'dil': dil_y, 'sobretiro': st_y, 'max_tasa': max_ty, 'flujo_max': flujo_y, 'n_inf': 8}
        res_new, ce_x_n, ce_y_n, p_eff = _replanificar_itci_dinamico_2f(
            res_prev, pac, sup_new, t_ef=t_ef, modo_itci=modo_itci,
            p_target_new=_norm_target_sup(sup_new, meta_nueva), pct_op_new=float(balance_y_pct),
            ce_x_man=float(ce_new.get(fx, ce_x[-1])), ce_y_man=float(ce_new.get(fy, ce_y[-1])),
            t_trans_min=float(t_transicion_min), relevo_dinamico=bool(opt_coagente),
            cx_cfg=cx_d, cy_cfg=cy_d, dt=0.1,
            mantener_efecto_transicion=bool(mantener_efecto_transicion),
        )
        mask_h = res_new.t <= t_h + 1e-6
        t_out = res_new.t[mask_h]
        inf_xh = filtrar_infusiones_hasta(res_new.inf_prop_clin, t_h)
        inf_yh = filtrar_infusiones_hasta(res_new.inf_remi_clin, t_h)
        dos_x = None if es_inhalatorio(fx) else calcular_dosis_acum_clin(t_out, inf_xh, fx, uni_x, pac.peso, dil_x)
        dos_y = None if es_inhalatorio(fy) else calcular_dosis_acum_clin(t_out, inf_yh, fy, uni_y, pac.peso, dil_y)
        return {
            'tipo': '2f',
            'par': f"{fx} + {fy}",
            't_actual_min': round(float(t_actual_min), 3),
            't_cambio_min': round(float(t_ef), 3),
            'ce_objetivo_x': round(float(ce_x_n), 4),
            'ce_objetivo_y': round(float(ce_y_n), 4),
            'efecto_objetivo': round(float(p_eff), 3),
            'tiempo': clean_arr(t_out),
            'cp_x': clean_arr(res_new.cp_prop[mask_h]),
            'ce_x': clean_arr(res_new.ce_prop[mask_h]),
            'cp_y': clean_arr(res_new.cp_remi[mask_h]),
            'ce_y': clean_arr(res_new.ce_remi[mask_h]),
            'efecto': clean_arr(res_new.prob_efecto[mask_h]),
            'infusiones_x': _serializar_infusiones_clin(inf_xh, fx, uni_x, pac.peso, dil_x, pk_x),
            'infusiones_y': _serializar_infusiones_clin(inf_yh, fy, uni_y, pac.peso, dil_y, pk_y),
            'dosis_total_mg_x': dos_x['dosis_total_mg'] if dos_x else None,
            'dosis_total_ml_x': dos_x['dosis_total_ml'] if dos_x else None,
            'dosis_total_mg_y': dos_y['dosis_total_mg'] if dos_y else None,
            'dosis_total_ml_y': dos_y['dosis_total_ml'] if dos_y else None,
        }

    # 3F dynamic replan
    clave_t, tri_cfg = _resolver_triplete_3f(farmacos)
    fx, fy, fz = clave_t
    mod_k = modelo_nuevo if modelo_nuevo in tri_cfg['modelos'] else tri_cfg['default_ind']
    sup_new = tri_cfg['modelos'][mod_k]
    t_grid = np.linspace(0.0, t_h, max(60, int(round(t_h * 10)) + 1))
    pks, cps, ces, xs, infs_c, infs_a, cfgs_d = {}, {}, {}, {}, {}, {}, {}
    for fn in clave_t:
        c = configs.get(fn, {})
        pk = construir_pk_farmaco(
            fn, c.get('modelo_pk', ''), c.get('ke0_tpeak', ''), pac,
            fr_rpm=float(c.get('fr_rpm', 12.0)), vt_ml=float(c.get('vt_ml', 500.0)),
            fgf_ind=float(c.get('fgf_ind', 8.0)), fgf_mant=float(c.get('fgf_mant', 2.0)),
        )
        dil = float(c.get('dilucion_ug_ml', _DILUCION_DEF_IV.get(fn, 10000.0)))
        uni = str(c.get('unidad', _UNIDAD_DEF_IV.get(fn, 'ml/h')))
        ic = [(float(a), float(b), float(v)) for a, b, v in infusiones_previas.get(fn, [])]
        fac = 1.0 if es_inhalatorio(fn) else float(_factor_unidad_iv(fn, uni, pac.peso, dil)[0])
        ia = [(a, b, v / max(fac, 1e-12)) for a, b, v in ic]
        cp_f, ce_f, x_f = pk.simular_con_estados(t_grid, ia)
        pks[fn], cps[fn], ces[fn], xs[fn], infs_c[fn], infs_a[fn] = pk, cp_f, ce_f, x_f, ic, ia
        cfgs_d[fn] = {
            'unidad': uni, 'dil': dil,
            'sobretiro': float(c.get('sobretiro_cp_pct', 50.0)),
            'max_tasa': float(c.get('max_tasa', _LIMITES_CARGA_DEF.get(fn, 100.0))),
            'flujo_max': float(c.get('flujo_max_ml_h', 1200.0)),
            'n_inf': 8,
        }
    res_prev_3 = ResultadoPlanTriple(
        farmaco_x=fx, farmaco_y=fy, farmaco_z=fz,
        pk_x=pks[fx], pk_y=pks[fy], pk_z=pks[fz],
        ce_x_obj=float(ces[fx][-1]), ce_y_obj=float(ces[fy][-1]), ce_z_obj=float(ces[fz][-1]),
        t=t_grid, cp_x=cps[fx], ce_x=ces[fx], cp_y=cps[fy], ce_y=ces[fy], cp_z=cps[fz], ce_z=ces[fz],
        x_x=xs[fx], x_y=xs[fy], x_z=xs[fz],
        prob_efecto=sup_new.evaluar(ces[fx], ces[fy], ces[fz]),
        inf_x_abs=infs_a[fx], inf_x_clin=infs_c[fx],
        inf_y_abs=infs_a[fy], inf_y_clin=infs_c[fy],
        inf_z_abs=infs_a[fz], inf_z_clin=infs_c[fz],
        sugeridos_corte={}, unidad_x=cfgs_d[fx]['unidad'], unidad_y=cfgs_d[fy]['unidad'], unidad_z=cfgs_d[fz]['unidad'],
    )
    res_n3, cx_n, cy_n, cz_n, p_eff = _replanificar_itci_dinamico_3f(
        res_prev_3, pac, sup_new, t_ef=t_ef, modo_itci=modo_itci,
        p_target_new=_norm_target_sup(sup_new, meta_nueva), pct_op_new=float(balance_y_pct),
        fondo_idx=2, bal_idx=1, ce_fondo=float(ce_new.get(fz, ces[fz][-1])),
        ce_x_man=float(ce_new.get(fx, ces[fx][-1])),
        ce_y_man=float(ce_new.get(fy, ces[fy][-1])),
        ce_z_man=float(ce_new.get(fz, ces[fz][-1])),
        t_trans_min=float(t_transicion_min), relevo_dinamico=bool(opt_coagente),
        dx=cfgs_d[fx], dy=cfgs_d[fy], dz=cfgs_d[fz], dt=0.1,
    )
    mask_h = res_n3.t <= t_h + 1e-6
    t_out = res_n3.t[mask_h]
    return {
        'tipo': '3f',
        'triplete': " + ".join(clave_t),
        't_actual_min': round(float(t_actual_min), 3),
        't_cambio_min': round(float(t_ef), 3),
        'ce_objetivos': {fx: round(float(cx_n), 4), fy: round(float(cy_n), 4), fz: round(float(cz_n), 4)},
        'efecto_objetivo': round(float(p_eff), 3),
        'tiempo': clean_arr(t_out),
        'efecto': clean_arr(res_n3.prob_efecto[mask_h]),
        'infusiones': {
            fx: _serializar_infusiones_clin(filtrar_infusiones_hasta(res_n3.inf_x_clin, t_h), fx, cfgs_d[fx]['unidad'], pac.peso, cfgs_d[fx]['dil'], pks[fx]),
            fy: _serializar_infusiones_clin(filtrar_infusiones_hasta(res_n3.inf_y_clin, t_h), fy, cfgs_d[fy]['unidad'], pac.peso, cfgs_d[fy]['dil'], pks[fy]),
            fz: _serializar_infusiones_clin(filtrar_infusiones_hasta(res_n3.inf_z_clin, t_h), fz, cfgs_d[fz]['unidad'], pac.peso, cfgs_d[fz]['dil'], pks[fz]),
        },
    }
