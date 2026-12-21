"""
Motor puro de projeção e consolidação do IPD via Média Móvel de 3 meses (MM3) Indireta.

Regras implementadas:
- Metodologia exclusiva: MM3 Indireta (Macro e Micro projetados separadamente).
- Janela causal: últimos 3 meses anteriores [t-3, t-2, t-1], usando Alternativa 2
  (média apenas dos meses válidos disponíveis na janela, sem ffill).
- Horizonte máximo piloto: 3 meses futuros (h <= 3) além do último mês realizado.
- Restrições físicas auditáveis: preserva valores observados e sinaliza inconsistências
  em vez de mascarar Micro_obs > Macro_proj como IPD = 0%.
- Consolidação Global e Anual por balanço volumétrico ponderado estritamente pareado.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Optional
import pandas as pd

from appSM.domain.outliers import tratar_outliers_modified_zscore

IPD_CYCLE_DAY = 18
MAX_HORIZON_MONTHS = 3
MIN_PERIOD_DAYS = 28
MAX_PERIOD_MONTHS = 12


class HorizonExceededError(ValueError):
    """Solicitação excede o horizonte máximo piloto de 3 meses futuros."""


def _to_month_start(value: date | str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Mês de referência inválido: {value}")
    return ts.to_period("M").to_timestamp()


def cycle_bounds_for_month(
    reference_month: date | str | pd.Timestamp,
    cycle_day: int = IPD_CYCLE_DAY,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Retorna (inicio_inclusivo, fim_exclusivo) do ciclo [18/(M-1), 18/M) para a competência."""
    comp = _to_month_start(reference_month)
    prev_month = comp - pd.DateOffset(months=1)
    start = pd.Timestamp(year=prev_month.year, month=prev_month.month, day=cycle_day)
    end_exclusive = pd.Timestamp(year=comp.year, month=comp.month, day=cycle_day)
    return start, end_exclusive


def cycle_days_for_month(
    reference_month: date | str | pd.Timestamp,
    cycle_day: int = IPD_CYCLE_DAY,
) -> int:
    """Retorna a quantidade exata de dias do ciclo [inicio, fim) (28, 29, 30 ou 31)."""
    start, end_exclusive = cycle_bounds_for_month(reference_month, cycle_day=cycle_day)
    return int((end_exclusive - start).days)


def date_to_cycle_competence(
    value: date | str | pd.Timestamp,
    cycle_day: int = IPD_CYCLE_DAY,
) -> pd.Timestamp:
    """Mapeia uma data/timestamp local para a competência (YYYY-MM-01) do ciclo [18, 18)."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Data inválida para competência de ciclo: {value}")
    comp = ts.to_period("M").to_timestamp()
    if ts.day >= cycle_day:
        comp = comp + pd.DateOffset(months=1)
    return comp


def series_to_cycle_competence(
    dt_series: pd.Series,
    cycle_day: int = IPD_CYCLE_DAY,
) -> pd.Series:
    """Versão vetorizada de `date_to_cycle_competence` para Series datetime local naive."""
    month_start = dt_series.dt.to_period("M").dt.to_timestamp()
    next_month_start = (dt_series.dt.to_period("M") + 1).dt.to_timestamp()
    return month_start.where(dt_series.dt.day < cycle_day, next_month_start)


def _month_diff(target: pd.Timestamp, base: pd.Timestamp) -> int:
    return (target.year - base.year) * 12 + (target.month - base.month)


def validar_periodo_ipd(
    start_date: date | str | pd.Timestamp,
    end_date: date | str | pd.Timestamp,
    cycle_day: int = IPD_CYCLE_DAY,
) -> tuple[date, date, pd.Timestamp, pd.Timestamp, list[pd.Timestamp]]:
    """Valida a janela flexível de IPD (28 dias a 12 ciclos) e normaliza para competência de ciclo [18, 18)."""
    start_ts = pd.Timestamp(start_date)
    if pd.isna(start_ts):
        raise ValueError(f"Data inicial inválida: {start_date}")
    end_ts = pd.Timestamp(end_date)
    if pd.isna(end_ts):
        raise ValueError(f"Data final inválida: {end_date}")

    start_d = start_ts.date()
    end_d = end_ts.date()

    if start_d > end_d:
        raise ValueError("A data final (end_date) deve ser maior ou igual à data inicial (start_date).")

    is_canonical_cycle = start_d.day == cycle_day and end_d.day == cycle_day
    if is_canonical_cycle:
        span_days = (end_d - start_d).days
        if span_days < MIN_PERIOD_DAYS:
            raise ValueError(
                f"O período mínimo permitido é de {MIN_PERIOD_DAYS} dias (informado: {span_days} dias)."
            )
        max_end = (pd.Timestamp(start_d) + pd.DateOffset(months=MAX_PERIOD_MONTHS)).date()
        if end_d > max_end:
            raise ValueError(f"O período máximo permitido é de {MAX_PERIOD_MONTHS} meses (1 ano).")
        start_month = date_to_cycle_competence(start_d, cycle_day=cycle_day)
        end_month = date_to_cycle_competence(end_d - timedelta(days=1), cycle_day=cycle_day)
    else:
        span_days = (end_d - start_d).days + 1
        if span_days < MIN_PERIOD_DAYS:
            raise ValueError(
                f"O período mínimo permitido é de {MIN_PERIOD_DAYS} dias (informado: {span_days} dias)."
            )
        max_exclusive_end = (pd.Timestamp(start_d) + pd.DateOffset(months=MAX_PERIOD_MONTHS)).date()
        if end_d >= max_exclusive_end:
            raise ValueError(f"O período máximo permitido é de {MAX_PERIOD_MONTHS} meses (1 ano).")
        is_calendar_closed = (
            start_d.day == 1
            and end_d == (_to_month_start(end_d) + pd.offsets.MonthEnd(0)).date()
        )
        if is_calendar_closed:
            start_month = _to_month_start(start_d)
            end_month = _to_month_start(end_d)
        else:
            start_month = date_to_cycle_competence(start_d, cycle_day=cycle_day)
            effective_end = (end_d - timedelta(days=1)) if end_d.day == cycle_day else end_d
            end_month = date_to_cycle_competence(effective_end, cycle_day=cycle_day)

    if start_month > end_month:
        raise ValueError(
            f"A competência inicial ({start_month:%Y-%m}) deve ser menor ou igual à final ({end_month:%Y-%m})."
        )

    period_months = list(pd.date_range(start=start_month, end=end_month, freq="MS"))
    if len(period_months) > MAX_PERIOD_MONTHS:
        raise ValueError(
            f"Na competência mensal fechada ({start_month:%Y-%m} a {end_month:%Y-%m}), "
            f"o período abrange {len(period_months)} meses, excedendo o máximo de {MAX_PERIOD_MONTHS} meses."
        )

    return start_d, end_d, start_month, end_month, period_months


def _dates_normalized_to_closed_cycles(
    start_d: date,
    end_d: date,
    start_month: pd.Timestamp,
    end_month: pd.Timestamp,
    cycle_day: int = IPD_CYCLE_DAY,
) -> bool:
    """Indica se as datas solicitadas não coincidem exatamente com o ciclo [18, 18) das competências."""
    eff_start, _ = cycle_bounds_for_month(start_month, cycle_day=cycle_day)
    _, eff_end = cycle_bounds_for_month(end_month, cycle_day=cycle_day)
    return start_d != eff_start.date() or end_d != eff_end.date()


def _filter_series_before(df: pd.DataFrame, cutoff_month: pd.Timestamp) -> pd.DataFrame:
    """Restringe a série estritamente aos meses anteriores a `cutoff_month`."""
    if df.empty:
        return df.copy()
    filtered = df.copy()
    filtered["reference_month"] = pd.to_datetime(filtered["reference_month"]).dt.to_period("M").dt.to_timestamp()
    return filtered.loc[filtered["reference_month"] < cutoff_month].reset_index(drop=True)


def _sanear_macro_mm3(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Retira o excesso diário antes do teste mensal, preservando o realizado."""
    excesso = df.get("excesso_macro_m3", pd.Series(0.0, index=df.index)).fillna(0.0)
    base = df.assign(macro_m3=df["macro_m3"] - excesso)
    ajustada, mascara = tratar_outliers_modified_zscore(base, coluna="macro_m3")
    return ajustada, mascara | (excesso > 0)


def _compute_mm3(history_values: list[Optional[float]]) -> tuple[Optional[float], int]:
    """Calcula a média dos valores válidos disponíveis nos últimos 3 meses (Alternativa 2)."""
    window = [float(v) for v in history_values[-3:] if v is not None and pd.notna(v)]
    if not window:
        return None, 0
    return sum(window) / len(window), len(window)


def _compute_mm3_entries(
    history_entries: list[tuple[Optional[float], bool, bool]],
) -> tuple[Optional[float], int, int, int]:
    """
    Calcula a MM3 (Alternativa 2) rastreando composição da janela.

    Cada entrada é `(valor, is_observed, is_outlier_adjusted)`.
    Retorna `(media, total_usados, observados_usados, outliers_ajustados_usados)`.
    """
    last3 = history_entries[-3:]
    valid = [
        (float(v), bool(is_obs), bool(is_out))
        for v, is_obs, is_out in last3
        if v is not None and pd.notna(v)
    ]
    if not valid:
        return None, 0, 0, 0
    mean_val = sum(v for v, _, _ in valid) / len(valid)
    obs_used = sum(1 for _, is_obs, _ in valid if is_obs)
    out_used = sum(1 for _, _, is_out in valid if is_out)
    return mean_val, len(valid), obs_used, out_used


def _append_unique(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def _strip_internal_fields(point: dict[str, Any]) -> dict[str, Any]:
    """Remove campos internos de precisão total (prefixados com `_`) antes de expor na resposta."""
    return {k: v for k, v in point.items() if not k.startswith("_")}


def _calculate_ipd_percent(macro: Optional[float], micro: Optional[float]) -> Optional[float]:
    if macro is None or micro is None or pd.isna(macro) or pd.isna(micro) or macro <= 0:
        return None
    return ((macro - micro) / macro) * 100.0


def _build_eta_monthly_timeline(
    series_df: pd.DataFrame,
    target_end_month: pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
    allow_horizon_truncation: bool = False,
    strict_per_series_horizon: bool = False,
) -> dict[pd.Timestamp, dict[str, Any]]:
    """
    Constrói a linha do tempo mensal consolidada e projetada recursivamente até `target_end_month`.
    """
    df = series_df.copy()
    if df.empty:
        return {}

    df["reference_month"] = pd.to_datetime(df["reference_month"]).dt.to_period("M").dt.to_timestamp()
    df = df.sort_values("reference_month").drop_duplicates(subset=["reference_month"], keep="last")

    valid_macro_months = df.loc[df["macro_m3"].notna() & (df["macro_m3"] > 0), "reference_month"]
    valid_micro_months = df.loc[df["micro_m3"].notna() & (df["micro_m3"] > 0), "reference_month"]

    last_macro = valid_macro_months.max() if not valid_macro_months.empty else None
    last_micro = valid_micro_months.max() if not valid_micro_months.empty else None
    complete_mask = df["macro_m3"].notna() & (df["macro_m3"] > 0) & df["micro_m3"].notna() & (df["micro_m3"] > 0)
    last_complete = df.loc[complete_mask, "reference_month"].max() if complete_mask.any() else None

    if last_macro is None and last_micro is None:
        return {}

    # O horizonte futuro é medido a partir do último mês com algum dado realizado válido
    ref_candidates = [m for m in (last_macro, last_micro) if m is not None]
    last_any_realized = max(ref_candidates)
    horizon_to_target = _month_diff(target_end_month, last_any_realized)
    if not allow_horizon_truncation:
        if horizon_to_target > max_horizon:
            raise HorizonExceededError(
                f"Horizonte solicitado ({horizon_to_target} meses após {last_any_realized:%Y-%m}) "
                f"excede o limite operacional de {max_horizon} meses."
            )
        if strict_per_series_horizon:
            if last_macro is not None and _month_diff(target_end_month, last_macro) > max_horizon:
                h_mac = _month_diff(target_end_month, last_macro)
                raise HorizonExceededError(
                    f"Horizonte de macromedição solicitado ({h_mac} meses após {last_macro:%Y-%m}) "
                    f"excede o limite operacional de {max_horizon} meses."
                )
            if last_micro is not None and _month_diff(target_end_month, last_micro) > max_horizon:
                h_mic = _month_diff(target_end_month, last_micro)
                raise HorizonExceededError(
                    f"Horizonte de micromedição solicitado ({h_mic} meses após {last_micro:%Y-%m}) "
                    f"excede o limite operacional de {max_horizon} meses."
                )

    # Saneamento de outliers não-destrutivo via Modified Z-Score (substituição pela mediana na janela MM3)
    df_macro_clean, macro_outlier_mask = _sanear_macro_mm3(df)
    df_micro_clean, micro_outlier_mask = tratar_outliers_modified_zscore(df, coluna="micro_m3", limiar=3.5)

    macro_mm3_by_month = {
        row["reference_month"]: float(row["macro_m3"])
        for _, row in df_macro_clean.iterrows()
        if pd.notna(row.get("macro_m3")) and float(row["macro_m3"]) > 0
    }
    micro_mm3_by_month = {
        row["reference_month"]: float(row["micro_m3"])
        for _, row in df_micro_clean.iterrows()
        if pd.notna(row.get("micro_m3")) and float(row["micro_m3"]) > 0
    }
    macro_is_outlier_by_month = {
        df.loc[idx, "reference_month"]: bool(macro_outlier_mask.loc[idx])
        for idx in df.index
    }
    micro_is_outlier_by_month = {
        df.loc[idx, "reference_month"]: bool(micro_outlier_mask.loc[idx])
        for idx in df.index
    }

    start_month = df["reference_month"].min()
    end_month = max(target_end_month, df["reference_month"].max())
    all_months = pd.date_range(start=start_month, end=end_month, freq="MS")

    rows_by_month = {
        row["reference_month"]: row for _, row in df.iterrows()
    }

    macro_history: list[tuple[Optional[float], bool, bool]] = []
    micro_history: list[tuple[Optional[float], bool, bool]] = []
    timeline: dict[pd.Timestamp, dict[str, Any]] = {}

    for m in all_months:
        raw_row = rows_by_month.get(m)
        obs_macro = float(raw_row["macro_m3"]) if raw_row is not None and pd.notna(raw_row.get("macro_m3")) and raw_row["macro_m3"] > 0 else None
        obs_micro = float(raw_row["micro_m3"]) if raw_row is not None and pd.notna(raw_row.get("micro_m3")) and raw_row["micro_m3"] > 0 else None
        macro_src_obs = str(raw_row.get("macro_source") or "OPERATIONAL_DB") if raw_row is not None else None
        micro_src_obs = str(raw_row.get("micro_source") or "OPERATIONAL_DB") if raw_row is not None else None

        warnings: list[str] = []
        physical_constraint_applied = False
        inconsistent_physical = False
        raw_proj_macro = None

        if obs_macro is not None:
            macro_val = obs_macro
            macro_source = macro_src_obs
            macro_obs_used = 0
            macro_proj_in_win = 0
            macro_out_in_win = 0
            if macro_is_outlier_by_month.get(m, False):
                _append_unique(warnings, "MACRO_OUTLIER_DETECTED")
        elif last_macro is not None and _month_diff(m, last_macro) > max_horizon:
            macro_val = None
            macro_source = "MISSING"
            macro_obs_used = 0
            macro_proj_in_win = 0
            macro_out_in_win = 0
            _append_unique(warnings, "MACRO_HORIZON_EXCEEDED")
        else:
            macro_val, macro_tot_used, macro_obs_used, macro_out_in_win = _compute_mm3_entries(macro_history)
            macro_proj_in_win = macro_tot_used - macro_obs_used
            macro_source = "PROJECTED_MM3" if macro_val is not None else "MISSING"
            if macro_val is not None and macro_val < 0:
                macro_val = 0.0
                physical_constraint_applied = True

        if obs_micro is not None:
            micro_val = obs_micro
            micro_source = micro_src_obs
            micro_obs_used = 0
            micro_proj_in_win = 0
            micro_out_in_win = 0
            if micro_is_outlier_by_month.get(m, False):
                _append_unique(warnings, "MICRO_OUTLIER_DETECTED")
        elif last_micro is not None and _month_diff(m, last_micro) > max_horizon:
            micro_val = None
            micro_source = "MISSING"
            micro_obs_used = 0
            micro_proj_in_win = 0
            micro_out_in_win = 0
            _append_unique(warnings, "MICRO_HORIZON_EXCEEDED")
        else:
            micro_val, micro_tot_used, micro_obs_used, micro_out_in_win = _compute_mm3_entries(micro_history)
            micro_proj_in_win = micro_tot_used - micro_obs_used
            micro_source = "PROJECTED_MM3" if micro_val is not None else "MISSING"
            if micro_val is not None and micro_val < 0:
                micro_val = 0.0
                physical_constraint_applied = True

        if (obs_macro is None and macro_out_in_win > 0) or (obs_micro is None and micro_out_in_win > 0):
            _append_unique(warnings, "OUTLIER_ADJUSTED_HISTORY_USED")
        if (obs_macro is None and macro_proj_in_win > 0) or (obs_micro is None and micro_proj_in_win > 0):
            _append_unique(warnings, "RECURSIVE_PROJECTION_USED")

        # Verificação de restrições físicas sem mascaramento silencioso
        if macro_val is not None and micro_val is not None and micro_val > macro_val:
            if obs_macro is None and obs_micro is None:
                micro_val = macro_val
                physical_constraint_applied = True
                _append_unique(warnings, "PROJECTED_MICRO_CLAMPED_TO_MACRO")
            else:
                inconsistent_physical = True
                raw_proj_macro = macro_val if obs_macro is None else None
                _append_unique(warnings, "MICRO_EXCEEDS_MACRO_INCONSISTENCY")

        both_obs = obs_macro is not None and obs_micro is not None
        both_proj = obs_macro is None and obs_micro is None and macro_val is not None and micro_val is not None
        if macro_val is None or micro_val is None:
            data_type = "INSUFFICIENT_HISTORY"
            quality_status = "INSUFFICIENT_HISTORY"
            _append_unique(warnings, "INSUFFICIENT_HISTORY")
            hist_used_final = 0
            proj_in_win_final = 0
        elif both_obs:
            data_type = "HISTORICAL_COMPLEMENT" if macro_source in ("HISTORICAL_COMPLEMENT", "HISTORICAL_IMPUTED") else "REALIZED"
            quality_status = "INCONSISTENT" if inconsistent_physical else "VALID"
            hist_used_final = 3
            proj_in_win_final = 0
        elif both_proj:
            data_type = "PROJECTED"
            hist_used_final = min(macro_obs_used, micro_obs_used)
            proj_in_win_final = max(macro_proj_in_win, micro_proj_in_win)
            quality_status = "LOW_HISTORY_CONFIDENCE" if hist_used_final < 3 else "VALID"
            if hist_used_final < 3:
                _append_unique(warnings, "LOW_HISTORY_CONFIDENCE")
        else:
            data_type = "MIXED"
            hist_used_final = macro_obs_used if obs_macro is None else micro_obs_used
            proj_in_win_final = macro_proj_in_win if obs_macro is None else micro_proj_in_win
            if inconsistent_physical:
                quality_status = "INCONSISTENT"
            elif hist_used_final < 3:
                quality_status = "LOW_HISTORY_CONFIDENCE"
                _append_unique(warnings, "LOW_HISTORY_CONFIDENCE")
            else:
                quality_status = "VALID"

        horizon_step = max(0, _month_diff(m, last_complete)) if last_complete is not None else max(0, _month_diff(m, last_any_realized))

        if obs_macro is not None:
            macro_history.append((macro_mm3_by_month.get(m, obs_macro), True, macro_is_outlier_by_month.get(m, False)))
        elif last_macro is not None and m <= last_macro:
            macro_history.append((None, False, False))
        else:
            macro_history.append((macro_val, False, False))

        if obs_micro is not None:
            micro_history.append((micro_mm3_by_month.get(m, obs_micro), True, micro_is_outlier_by_month.get(m, False)))
        elif last_micro is not None and m <= last_micro:
            micro_history.append((None, False, False))
        else:
            micro_history.append((micro_val, False, False))

        ipd_pct = _calculate_ipd_percent(macro_val, micro_val)
        loss_m3 = (macro_val - micro_val) if (macro_val is not None and micro_val is not None) else None

        cycle_start, cycle_end = cycle_bounds_for_month(m)

        timeline[m] = {
            "referenceMonth": m.strftime("%Y-%m-%d"),
            "cycleStartDate": cycle_start.strftime("%Y-%m-%d"),
            "cycleEndDate": cycle_end.strftime("%Y-%m-%d"),
            "ipdPercent": round(ipd_pct, 2) if ipd_pct is not None else None,
            "macroVolumeM3": round(macro_val, 2) if macro_val is not None else None,
            "microVolumeM3": round(micro_val, 2) if micro_val is not None else None,
            "lossVolumeM3": round(loss_m3, 2) if loss_m3 is not None else None,
            "rawProjectedMacroM3": round(raw_proj_macro, 2) if raw_proj_macro is not None else None,
            "_raw_macro_m3": macro_val,
            "_raw_micro_m3": micro_val,
            "dataType": data_type,
            "macroSource": macro_source,
            "microSource": micro_source,
            "horizonStep": horizon_step,
            "availability": {
                "lastRealizedMicroMonth": last_micro.strftime("%Y-%m-%d") if last_micro is not None else None,
                "lastRealizedMacroMonth": last_macro.strftime("%Y-%m-%d") if last_macro is not None else None,
                "lastCompleteIpdMonth": last_complete.strftime("%Y-%m-%d") if last_complete is not None else None,
            },
            "quality": {
                "historyMonthsUsed": hist_used_final,
                "projectedMonthsInWindow": proj_in_win_final,
                "sufficientHistory": data_type != "INSUFFICIENT_HISTORY",
                "qualityStatus": quality_status,
                "physicalConstraintApplied": physical_constraint_applied,
                "inconsistentPhysicalBalance": inconsistent_physical,
                "warnings": warnings,
            },
        }

    return timeline


def projetar_ipd_mensal_eta(
    series_df: pd.DataFrame,
    sensor_id: str,
    eta_name: str,
    target_month: date | str | pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
) -> dict[str, Any]:
    """Funcionalidade 1: Projeção mensal do IPD individual por ETA."""
    target_ts = _to_month_start(target_month)
    historical_df = _filter_series_before(series_df, target_ts)
    timeline = _build_eta_monthly_timeline(
        historical_df,
        target_ts,
        max_horizon=max_horizon,
        strict_per_series_horizon=True,
    )
    point = timeline.get(target_ts)
    if point is None:
        cycle_start, cycle_end = cycle_bounds_for_month(target_ts)
        return {
            "etaId": sensor_id,
            "etaName": eta_name,
            "referenceMonth": target_ts.strftime("%Y-%m-%d"),
            "cycleStartDate": cycle_start.strftime("%Y-%m-%d"),
            "cycleEndDate": cycle_end.strftime("%Y-%m-%d"),
            "ipdPercent": None,
            "macroVolumeM3": None,
            "microVolumeM3": None,
            "lossVolumeM3": None,
            "dataType": "INSUFFICIENT_HISTORY",
            "macroSource": "MISSING",
            "microSource": "MISSING",
            "horizonStep": None,
            "availability": {
                "lastRealizedMicroMonth": None,
                "lastRealizedMacroMonth": None,
                "lastCompleteIpdMonth": None,
            },
            "quality": {
                "historyMonthsUsed": 0,
                "projectedMonthsInWindow": 0,
                "sufficientHistory": False,
                "qualityStatus": "INSUFFICIENT_HISTORY",
                "physicalConstraintApplied": False,
                "inconsistentPhysicalBalance": False,
                "warnings": ["INSUFFICIENT_HISTORY"],
            },
        }
    return {"etaId": sensor_id, "etaName": eta_name, **_strip_internal_fields(point)}


def projetar_ipd_anual_eta(
    series_df: pd.DataFrame,
    sensor_id: str,
    eta_name: str,
    year: int,
    max_horizon: int = MAX_HORIZON_MONTHS,
    cutoff_month: Optional[date | str | pd.Timestamp] = None,
) -> dict[str, Any]:
    """Funcionalidade 3: Consolidação/projeção anual do IPD individual por ETA."""
    december = pd.Timestamp(year=year, month=12, day=1)
    next_year_start = pd.Timestamp(year=year + 1, month=1, day=1)
    effective_cutoff = min(next_year_start, _to_month_start(cutoff_month)) if cutoff_month is not None else next_year_start
    historical_df = _filter_series_before(series_df, effective_cutoff)
    timeline = _build_eta_monthly_timeline(historical_df, december, max_horizon=max_horizon)

    year_months = [pd.Timestamp(year=year, month=m, day=1) for m in range(1, 13)]
    breakdown = []
    macro_total = 0.0
    micro_total = 0.0
    realized_months = 0
    projected_months = 0
    missing_months = 0
    warnings: list[str] = []

    for ym in year_months:
        pt = timeline.get(ym)
        if pt and pt.get("_raw_macro_m3") is not None and pt.get("_raw_micro_m3") is not None:
            macro_total += float(pt["_raw_macro_m3"])
            micro_total += float(pt["_raw_micro_m3"])
            if pt["dataType"] in ("REALIZED", "HISTORICAL_COMPLEMENT"):
                realized_months += 1
            else:
                projected_months += 1
            breakdown.append(_strip_internal_fields(pt))
        else:
            missing_months += 1

    paired_valid = realized_months + projected_months
    if paired_valid == 0:
        raise ValueError(f"Nenhum par válido encontrado para a ETA {sensor_id} no ano {year}.")

    if paired_valid < 12:
        warnings.append(f"PARTIAL_YEAR_CYCLE_{paired_valid}_MONTHS")

    ipd_weighted = _calculate_ipd_percent(macro_total, micro_total)
    data_type = "REALIZED" if projected_months == 0 else ("PROJECTED" if realized_months == 0 else "MIXED")

    return {
        "etaId": sensor_id,
        "etaName": eta_name,
        "referenceYear": year,
        "indicatorNature": "REALIZED_CONSOLIDATION" if projected_months == 0 else "MANAGEMENT_ESTIMATE",
        "ipdWeightedPercent": round(ipd_weighted, 2) if ipd_weighted is not None else None,
        "macroTotalM3": round(macro_total, 2),
        "microTotalM3": round(micro_total, 2),
        "lossTotalM3": round(macro_total - micro_total, 2),
        "dataType": data_type,
        "operationalPeriod": {
            "totalCycleMonths": 12,
            "pairedValidMonths": paired_valid,
            "realizedMonths": realized_months,
            "projectedMonths": projected_months,
            "missingMonths": missing_months,
        },
        "quality": {
            "sufficientHistory": paired_valid > 0,
            "warnings": warnings,
        },
        "monthlyBreakdown": breakdown,
    }


def _project_global_macro_timeline(
    global_macro_series: pd.DataFrame,
    target_end_month: pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
) -> dict[pd.Timestamp, dict[str, Any]]:
    """Projeta a macromedição global (RelatorioDiarioUnidade) via MM3 quando necessário."""
    if global_macro_series.empty:
        return {}
    df = global_macro_series.copy()
    df["reference_month"] = pd.to_datetime(df["reference_month"]).dt.to_period("M").dt.to_timestamp()
    df = df.sort_values("reference_month").drop_duplicates(subset=["reference_month"], keep="last")
    valid = df.loc[df["macro_m3"].notna() & (df["macro_m3"] > 0), "reference_month"]
    if valid.empty:
        return {}
    last_realized = valid.max()
    horizon = _month_diff(target_end_month, last_realized)
    if horizon > max_horizon:
        raise HorizonExceededError(
            f"Horizonte global solicitado ({horizon} meses após {last_realized:%Y-%m}) "
            f"excede o limite operacional de {max_horizon} meses."
        )

    df_macro_clean, macro_outlier_mask = _sanear_macro_mm3(df)
    macro_mm3_by_month = {
        row["reference_month"]: float(row["macro_m3"])
        for _, row in df_macro_clean.iterrows()
        if pd.notna(row.get("macro_m3")) and float(row["macro_m3"]) > 0
    }
    macro_is_outlier_by_month = {
        df.loc[idx, "reference_month"]: bool(macro_outlier_mask.loc[idx])
        for idx in df.index
    }

    all_months = pd.date_range(start=df["reference_month"].min(), end=max(target_end_month, df["reference_month"].max()), freq="MS")
    rows = {r["reference_month"]: r for _, r in df.iterrows()}
    hist: list[tuple[Optional[float], bool, bool]] = []
    out: dict[pd.Timestamp, dict[str, Any]] = {}

    for m in all_months:
        row = rows.get(m)
        obs = float(row["macro_m3"]) if row is not None and pd.notna(row.get("macro_m3")) and row["macro_m3"] > 0 else None
        warnings: list[str] = []
        if obs is not None:
            val, src, obs_used, proj_in_win = obs, "OPERATIONAL_DB", 3, 0
            if macro_is_outlier_by_month.get(m, False):
                _append_unique(warnings, "MACRO_OUTLIER_DETECTED")
        else:
            val, tot_used, obs_used, out_in_win = _compute_mm3_entries(hist)
            proj_in_win = tot_used - obs_used
            src = "PROJECTED_MM3" if val is not None else "MISSING"
            if out_in_win > 0:
                _append_unique(warnings, "OUTLIER_ADJUSTED_HISTORY_USED")
            if proj_in_win > 0:
                _append_unique(warnings, "RECURSIVE_PROJECTION_USED")

        if obs is not None:
            hist.append((macro_mm3_by_month.get(m, obs), True, macro_is_outlier_by_month.get(m, False)))
        elif m <= last_realized:
            hist.append((None, False, False))
        else:
            hist.append((val, False, False))

        out[m] = {
            "macroVolumeM3": round(val, 2) if val is not None else None,
            "_raw_macro_m3": val,
            "macroSource": src,
            "historyMonthsUsed": obs_used,
            "projectedMonthsInWindow": proj_in_win,
            "lastRealizedMacroMonth": last_realized.strftime("%Y-%m-%d"),
            "warnings": warnings,
        }
    return out


def projetar_ipd_mensal_global(
    eta_micro_series_map: dict[str, pd.DataFrame],
    global_macro_series: pd.DataFrame,
    target_month: date | str | pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
) -> dict[str, Any]:
    """
    Funcionalidade 2: Projeção mensal do IPD Global.
    Utiliza RelatorioDiarioUnidade para Macro Global e consolida Micro via MM3 das ETAs.
    """
    target_ts = _to_month_start(target_month)
    historical_macro = _filter_series_before(global_macro_series, target_ts)
    macro_tl = _project_global_macro_timeline(historical_macro, target_ts, max_horizon=max_horizon)
    macro_pt = macro_tl.get(target_ts)
    if macro_pt is None or macro_pt.get("_raw_macro_m3") is None:
        raise ValueError(f"Sem macromedição global válida ou histórico suficiente para {target_ts:%Y-%m}.")

    micro_total = 0.0
    represented = 0
    excluded = 0
    stale_etas = 0
    realized_etas = 0
    projected_etas = 0

    for sensor_id, df_eta in eta_micro_series_map.items():
        historical_eta = _filter_series_before(df_eta, target_ts)
        try:
            tl = _build_eta_monthly_timeline(historical_eta, target_ts, max_horizon=max_horizon)
        except HorizonExceededError:
            excluded += 1
            stale_etas += 1
            continue
        pt = tl.get(target_ts)
        if pt and pt.get("_raw_micro_m3") is not None:
            micro_total += float(pt["_raw_micro_m3"])
            represented += 1
            if pt["microSource"] == "OPERATIONAL_DB":
                realized_etas += 1
            else:
                projected_etas += 1
        else:
            excluded += 1

    if represented == 0:
        if stale_etas > 0 and stale_etas == len(eta_micro_series_map):
            raise HorizonExceededError(
                f"Todas as ETAs da unidade excederam o horizonte operacional de {max_horizon} meses para {target_ts:%Y-%m}."
            )
        raise ValueError(f"Nenhuma ETA com micromedição válida/projetável para {target_ts:%Y-%m}.")

    macro_val = float(macro_pt["_raw_macro_m3"])
    ipd_pct = _calculate_ipd_percent(macro_val, micro_total)
    total_expected = len(eta_micro_series_map)
    coverage_type = "FULL_PANEL" if excluded == 0 else "PARTIAL_PANEL"
    warnings: list[str] = []
    if coverage_type == "PARTIAL_PANEL":
        _append_unique(warnings, f"PARTIAL_ETA_COVERAGE_{represented}_OF_{total_expected}")
    if stale_etas > 0:
        _append_unique(warnings, f"STALE_ETAS_EXCLUDED_{stale_etas}")
    for w in macro_pt.get("warnings", []):
        _append_unique(warnings, w)
    if micro_total > macro_val:
        _append_unique(warnings, "MICRO_EXCEEDS_MACRO_INCONSISTENCY")

    data_type = "REALIZED" if (macro_pt["macroSource"] == "OPERATIONAL_DB" and projected_etas == 0) else (
        "PROJECTED" if (macro_pt["macroSource"] == "PROJECTED_MM3" and realized_etas == 0) else "MIXED"
    )

    cycle_start, cycle_end = cycle_bounds_for_month(target_ts)
    return {
        "referenceMonth": target_ts.strftime("%Y-%m-%d"),
        "cycleStartDate": cycle_start.strftime("%Y-%m-%d"),
        "cycleEndDate": cycle_end.strftime("%Y-%m-%d"),
        "ipdPercent": round(ipd_pct, 2) if ipd_pct is not None else None,
        "macroVolumeM3": round(macro_val, 2),
        "microVolumeM3": round(micro_total, 2),
        "lossVolumeM3": round(macro_val - micro_total, 2),
        "dataType": data_type,
        "macroSource": macro_pt["macroSource"],
        "representedEtasCount": represented,
        "totalExpectedEtasCount": total_expected,
        "realizedEtasCount": realized_etas,
        "projectedEtasCount": projected_etas,
        "excludedEtasCount": excluded,
        "coverageType": coverage_type,
        "quality": {
            "inconsistentPhysicalBalance": micro_total > macro_val,
            "warnings": warnings,
        },
    }


def projetar_ipd_anual_global(
    eta_micro_series_map: dict[str, pd.DataFrame],
    global_macro_series: pd.DataFrame,
    year: int,
    max_horizon: int = MAX_HORIZON_MONTHS,
    cutoff_month: Optional[date | str | pd.Timestamp] = None,
) -> dict[str, Any]:
    """Funcionalidade 4: Consolidação/projeção anual do IPD Global."""
    december = pd.Timestamp(year=year, month=12, day=1)
    next_year_start = pd.Timestamp(year=year + 1, month=1, day=1)
    effective_cutoff = min(next_year_start, _to_month_start(cutoff_month)) if cutoff_month is not None else next_year_start
    historical_macro = _filter_series_before(global_macro_series, effective_cutoff)
    macro_tl = _project_global_macro_timeline(historical_macro, december, max_horizon=max_horizon)
    eta_tls = {
        sid: _build_eta_monthly_timeline(
            _filter_series_before(df_eta, effective_cutoff),
            december,
            max_horizon=max_horizon,
            allow_horizon_truncation=True,
        )
        for sid, df_eta in eta_micro_series_map.items()
    }

    macro_total = 0.0
    micro_total = 0.0
    realized_vol_macro = 0.0
    projected_vol_macro = 0.0
    realized_months = 0
    projected_months = 0
    missing_months = 0
    monthly_breakdown = []

    for m in range(1, 13):
        ym = pd.Timestamp(year=year, month=m, day=1)
        m_pt = macro_tl.get(ym)
        if not m_pt or m_pt.get("_raw_macro_m3") is None:
            missing_months += 1
            continue

        micro_m = 0.0
        rep = 0
        proj_etas = 0
        for sid, tl in eta_tls.items():
            pt = tl.get(ym)
            if pt and pt.get("_raw_micro_m3") is not None:
                micro_m += float(pt["_raw_micro_m3"])
                rep += 1
                if pt["microSource"] == "PROJECTED_MM3":
                    proj_etas += 1

        if rep == 0:
            missing_months += 1
            continue

        mac_m = float(m_pt["_raw_macro_m3"])
        macro_total += mac_m
        micro_total += micro_m
        if m_pt["macroSource"] == "OPERATIONAL_DB":
            realized_vol_macro += mac_m
        else:
            projected_vol_macro += mac_m

        if m_pt["macroSource"] == "OPERATIONAL_DB" and proj_etas == 0:
            realized_months += 1
        else:
            projected_months += 1

        ipd_m = _calculate_ipd_percent(mac_m, micro_m)
        cycle_start_ym, cycle_end_ym = cycle_bounds_for_month(ym)
        monthly_breakdown.append({
            "referenceMonth": ym.strftime("%Y-%m-%d"),
            "cycleStartDate": cycle_start_ym.strftime("%Y-%m-%d"),
            "cycleEndDate": cycle_end_ym.strftime("%Y-%m-%d"),
            "macroVolumeM3": round(mac_m, 2),
            "microVolumeM3": round(micro_m, 2),
            "ipdPercent": round(ipd_m, 2) if ipd_m is not None else None,
            "representedEtasCount": rep,
        })

    if realized_months + projected_months == 0:
        raise ValueError(f"Nenhum dado global pareado válido encontrado para o ano {year}.")

    ipd_weighted = _calculate_ipd_percent(macro_total, micro_total)
    return {
        "referenceYear": year,
        "indicatorNature": "REALIZED_CONSOLIDATION" if projected_months == 0 else "MANAGEMENT_ESTIMATE",
        "ipdWeightedPercent": round(ipd_weighted, 2) if ipd_weighted is not None else None,
        "macroTotalM3": round(macro_total, 2),
        "microTotalM3": round(micro_total, 2),
        "lossTotalM3": round(macro_total - micro_total, 2),
        "volumeBreakdown": {
            "realizedMacroVolumeM3": round(realized_vol_macro, 2),
            "projectedMacroVolumeM3": round(projected_vol_macro, 2),
        },
        "operationalPeriod": {
            "pairedValidMonths": realized_months + projected_months,
            "realizedMonths": realized_months,
            "projectedMonths": projected_months,
            "missingMonths": missing_months,
        },
        "monthlyBreakdown": monthly_breakdown,
    }


def _build_reference_period_meta(
    start_d: date,
    end_d: date,
    start_month: pd.Timestamp,
    end_month: pd.Timestamp,
    total_cycle_months: int,
) -> dict[str, Any]:
    eff_cycle_start, _ = cycle_bounds_for_month(start_month)
    _, eff_cycle_end = cycle_bounds_for_month(end_month)
    return {
        "requestedStartDate": start_d.strftime("%Y-%m-%d"),
        "requestedEndDate": end_d.strftime("%Y-%m-%d"),
        "effectiveStartMonth": start_month.strftime("%Y-%m-%d"),
        "effectiveEndMonth": end_month.strftime("%Y-%m-%d"),
        "effectiveCycleStartDate": eff_cycle_start.strftime("%Y-%m-%d"),
        "effectiveCycleEndDate": eff_cycle_end.strftime("%Y-%m-%d"),
        "totalCycleMonths": total_cycle_months,
    }


def projetar_ipd_periodo_eta(
    series_df: pd.DataFrame,
    sensor_id: str,
    eta_name: str,
    start_date: date | str | pd.Timestamp,
    end_date: date | str | pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
    cutoff_month: Optional[date | str | pd.Timestamp] = None,
) -> dict[str, Any]:
    """Consolidação/projeção por período flexível do IPD individual por ETA."""
    start_d, end_d, start_month, end_month, period_months = validar_periodo_ipd(start_date, end_date)
    next_after_end = end_month + pd.DateOffset(months=1)
    effective_cutoff = min(next_after_end, _to_month_start(cutoff_month)) if cutoff_month is not None else next_after_end
    historical_df = _filter_series_before(series_df, effective_cutoff)
    timeline = _build_eta_monthly_timeline(historical_df, end_month, max_horizon=max_horizon)

    breakdown = []
    macro_total = 0.0
    micro_total = 0.0
    realized_months = 0
    projected_months = 0
    missing_months = 0
    warnings: list[str] = []

    for pm in period_months:
        pt = timeline.get(pm)
        if pt and pt.get("_raw_macro_m3") is not None and pt.get("_raw_micro_m3") is not None:
            macro_total += float(pt["_raw_macro_m3"])
            micro_total += float(pt["_raw_micro_m3"])
            if pt["dataType"] in ("REALIZED", "HISTORICAL_COMPLEMENT"):
                realized_months += 1
            else:
                projected_months += 1
            breakdown.append(_strip_internal_fields(pt))
        else:
            missing_months += 1

    total_cycle_months = len(period_months)
    paired_valid = realized_months + projected_months
    if paired_valid == 0:
        raise ValueError(
            f"Nenhum par válido encontrado para a ETA {sensor_id} no período {start_month:%Y-%m} a {end_month:%Y-%m}."
        )

    if paired_valid < total_cycle_months:
        _append_unique(warnings, f"PARTIAL_PERIOD_CYCLE_{paired_valid}_OF_{total_cycle_months}_MONTHS")
    if _dates_normalized_to_closed_cycles(start_d, end_d, start_month, end_month):
        _append_unique(warnings, "DATES_NORMALIZED_TO_CLOSED_CYCLES")

    ipd_weighted = _calculate_ipd_percent(macro_total, micro_total)
    data_type = "REALIZED" if projected_months == 0 else ("PROJECTED" if realized_months == 0 else "MIXED")

    return {
        "etaId": sensor_id,
        "etaName": eta_name,
        "referencePeriod": _build_reference_period_meta(
            start_d, end_d, start_month, end_month, total_cycle_months
        ),
        "indicatorNature": "REALIZED_CONSOLIDATION" if projected_months == 0 else "MANAGEMENT_ESTIMATE",
        "ipdWeightedPercent": round(ipd_weighted, 2) if ipd_weighted is not None else None,
        "macroTotalM3": round(macro_total, 2),
        "microTotalM3": round(micro_total, 2),
        "lossTotalM3": round(macro_total - micro_total, 2),
        "dataType": data_type,
        "operationalPeriod": {
            "totalCycleMonths": total_cycle_months,
            "pairedValidMonths": paired_valid,
            "realizedMonths": realized_months,
            "projectedMonths": projected_months,
            "missingMonths": missing_months,
        },
        "quality": {
            "sufficientHistory": paired_valid > 0,
            "warnings": warnings,
        },
        "monthlyBreakdown": breakdown,
    }


def projetar_ipd_periodo_global(
    eta_micro_series_map: dict[str, pd.DataFrame],
    global_macro_series: pd.DataFrame,
    start_date: date | str | pd.Timestamp,
    end_date: date | str | pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
    cutoff_month: Optional[date | str | pd.Timestamp] = None,
) -> dict[str, Any]:
    """Consolidação/projeção por período flexível do IPD Global."""
    start_d, end_d, start_month, end_month, period_months = validar_periodo_ipd(start_date, end_date)
    next_after_end = end_month + pd.DateOffset(months=1)
    effective_cutoff = min(next_after_end, _to_month_start(cutoff_month)) if cutoff_month is not None else next_after_end
    historical_macro = _filter_series_before(global_macro_series, effective_cutoff)
    macro_tl = _project_global_macro_timeline(historical_macro, end_month, max_horizon=max_horizon)
    eta_tls = {
        sid: _build_eta_monthly_timeline(
            _filter_series_before(df_eta, effective_cutoff),
            end_month,
            max_horizon=max_horizon,
            allow_horizon_truncation=True,
        )
        for sid, df_eta in eta_micro_series_map.items()
    }

    macro_total = 0.0
    micro_total = 0.0
    realized_vol_macro = 0.0
    projected_vol_macro = 0.0
    realized_months = 0
    projected_months = 0
    missing_months = 0
    warnings: list[str] = []
    monthly_breakdown = []

    for pm in period_months:
        m_pt = macro_tl.get(pm)
        if not m_pt or m_pt.get("_raw_macro_m3") is None:
            missing_months += 1
            continue

        micro_m = 0.0
        rep = 0
        proj_etas = 0
        for tl in eta_tls.values():
            pt = tl.get(pm)
            if pt and pt.get("_raw_micro_m3") is not None:
                micro_m += float(pt["_raw_micro_m3"])
                rep += 1
                if pt["microSource"] == "PROJECTED_MM3":
                    proj_etas += 1

        if rep == 0:
            missing_months += 1
            continue

        for warning in m_pt["warnings"]:
            if warning in ("MACRO_OUTLIER_DETECTED", "OUTLIER_ADJUSTED_HISTORY_USED"):
                _append_unique(warnings, warning)
        mac_m = float(m_pt["_raw_macro_m3"])
        macro_total += mac_m
        micro_total += micro_m
        if m_pt["macroSource"] == "OPERATIONAL_DB":
            realized_vol_macro += mac_m
        else:
            projected_vol_macro += mac_m

        if m_pt["macroSource"] == "OPERATIONAL_DB" and proj_etas == 0:
            realized_months += 1
        else:
            projected_months += 1

        ipd_m = _calculate_ipd_percent(mac_m, micro_m)
        cycle_start_pm, cycle_end_pm = cycle_bounds_for_month(pm)
        monthly_breakdown.append({
            "referenceMonth": pm.strftime("%Y-%m-%d"),
            "cycleStartDate": cycle_start_pm.strftime("%Y-%m-%d"),
            "cycleEndDate": cycle_end_pm.strftime("%Y-%m-%d"),
            "macroVolumeM3": round(mac_m, 2),
            "microVolumeM3": round(micro_m, 2),
            "ipdPercent": round(ipd_m, 2) if ipd_m is not None else None,
            "representedEtasCount": rep,
        })

    total_cycle_months = len(period_months)
    paired_valid = realized_months + projected_months
    if paired_valid == 0:
        raise ValueError(
            f"Nenhum dado global pareado válido encontrado para o período {start_month:%Y-%m} a {end_month:%Y-%m}."
        )

    if paired_valid < total_cycle_months:
        _append_unique(warnings, f"PARTIAL_PERIOD_CYCLE_{paired_valid}_OF_{total_cycle_months}_MONTHS")
    if _dates_normalized_to_closed_cycles(start_d, end_d, start_month, end_month):
        _append_unique(warnings, "DATES_NORMALIZED_TO_CLOSED_CYCLES")
    inconsistent_balance = micro_total > macro_total
    if inconsistent_balance:
        _append_unique(warnings, "MICRO_EXCEEDS_MACRO_INCONSISTENCY")

    ipd_weighted = _calculate_ipd_percent(macro_total, micro_total)
    data_type = "REALIZED" if projected_months == 0 else ("PROJECTED" if realized_months == 0 else "MIXED")

    return {
        "referencePeriod": _build_reference_period_meta(
            start_d, end_d, start_month, end_month, total_cycle_months
        ),
        "indicatorNature": "REALIZED_CONSOLIDATION" if projected_months == 0 else "MANAGEMENT_ESTIMATE",
        "ipdWeightedPercent": round(ipd_weighted, 2) if ipd_weighted is not None else None,
        "macroTotalM3": round(macro_total, 2),
        "microTotalM3": round(micro_total, 2),
        "lossTotalM3": round(macro_total - micro_total, 2),
        "dataType": data_type,
        "volumeBreakdown": {
            "realizedMacroVolumeM3": round(realized_vol_macro, 2),
            "projectedMacroVolumeM3": round(projected_vol_macro, 2),
        },
        "operationalPeriod": {
            "totalCycleMonths": total_cycle_months,
            "pairedValidMonths": paired_valid,
            "realizedMonths": realized_months,
            "projectedMonths": projected_months,
            "missingMonths": missing_months,
        },
        "quality": {
            "sufficientHistory": paired_valid > 0,
            "inconsistentPhysicalBalance": inconsistent_balance,
            "warnings": warnings,
        },
        "monthlyBreakdown": monthly_breakdown,
    }
