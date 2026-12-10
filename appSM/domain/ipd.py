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

from datetime import date
from typing import Any, Optional
import pandas as pd

MAX_HORIZON_MONTHS = 3


class HorizonExceededError(ValueError):
    """Solicitação excede o horizonte máximo piloto de 3 meses futuros."""


def _to_month_start(value: date | str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Mês de referência inválido: {value}")
    return ts.to_period("M").to_timestamp()


def _month_diff(target: pd.Timestamp, base: pd.Timestamp) -> int:
    return (target.year - base.year) * 12 + (target.month - base.month)


def _filter_series_before(df: pd.DataFrame, cutoff_month: pd.Timestamp) -> pd.DataFrame:
    """Restringe a série estritamente aos meses anteriores a `cutoff_month`."""
    if df.empty:
        return df.copy()
    filtered = df.copy()
    filtered["reference_month"] = pd.to_datetime(filtered["reference_month"]).dt.to_period("M").dt.to_timestamp()
    return filtered.loc[filtered["reference_month"] < cutoff_month].reset_index(drop=True)


def _compute_mm3(history_values: list[Optional[float]]) -> tuple[Optional[float], int]:
    """Calcula a média dos valores válidos disponíveis nos últimos 3 meses (Alternativa 2)."""
    window = [float(v) for v in history_values[-3:] if v is not None and pd.notna(v)]
    if not window:
        return None, 0
    return sum(window) / len(window), len(window)


def _calculate_ipd_percent(macro: Optional[float], micro: Optional[float]) -> Optional[float]:
    if macro is None or micro is None or pd.isna(macro) or pd.isna(micro) or macro <= 0:
        return None
    return ((macro - micro) / macro) * 100.0


def _build_eta_monthly_timeline(
    series_df: pd.DataFrame,
    target_end_month: pd.Timestamp,
    max_horizon: int = MAX_HORIZON_MONTHS,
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
    valid_micro_months = df.loc[df["micro_m3"].notna() & (df["micro_m3"] >= 0), "reference_month"]

    last_macro = valid_macro_months.max() if not valid_macro_months.empty else None
    last_micro = valid_micro_months.max() if not valid_micro_months.empty else None
    complete_mask = df["macro_m3"].notna() & (df["macro_m3"] > 0) & df["micro_m3"].notna() & (df["micro_m3"] >= 0)
    last_complete = df.loc[complete_mask, "reference_month"].max() if complete_mask.any() else None

    if last_macro is None and last_micro is None:
        return {}

    # O horizonte futuro é medido a partir do último mês com algum dado realizado válido
    ref_candidates = [m for m in (last_macro, last_micro) if m is not None]
    last_any_realized = max(ref_candidates)
    horizon_to_target = _month_diff(target_end_month, last_any_realized)
    if horizon_to_target > max_horizon:
        raise HorizonExceededError(
            f"Horizonte solicitado ({horizon_to_target} meses após {last_any_realized:%Y-%m}) "
            f"excede o limite operacional de {max_horizon} meses."
        )

    start_month = df["reference_month"].min()
    end_month = max(target_end_month, df["reference_month"].max())
    all_months = pd.date_range(start=start_month, end=end_month, freq="MS")

    rows_by_month = {
        row["reference_month"]: row for _, row in df.iterrows()
    }

    macro_history: list[Optional[float]] = []
    micro_history: list[Optional[float]] = []
    timeline: dict[pd.Timestamp, dict[str, Any]] = {}

    for m in all_months:
        raw_row = rows_by_month.get(m)
        obs_macro = float(raw_row["macro_m3"]) if raw_row is not None and pd.notna(raw_row.get("macro_m3")) and raw_row["macro_m3"] > 0 else None
        obs_micro = float(raw_row["micro_m3"]) if raw_row is not None and pd.notna(raw_row.get("micro_m3")) and raw_row["micro_m3"] >= 0 else None
        macro_src_obs = str(raw_row.get("macro_source") or "OPERATIONAL_DB") if raw_row is not None else None
        micro_src_obs = str(raw_row.get("micro_source") or "OPERATIONAL_DB") if raw_row is not None else None

        warnings: list[str] = []
        physical_constraint_applied = False
        inconsistent_physical = False
        raw_proj_macro = None

        if obs_macro is not None:
            macro_val = obs_macro
            macro_source = macro_src_obs
            macro_hist_used = 0
        else:
            macro_val, macro_hist_used = _compute_mm3(macro_history)
            macro_source = "PROJECTED_MM3" if macro_val is not None else "MISSING"
            if macro_val is not None and macro_val < 0:
                macro_val = 0.0
                physical_constraint_applied = True

        if obs_micro is not None:
            micro_val = obs_micro
            micro_source = micro_src_obs
            micro_hist_used = 0
        else:
            micro_val, micro_hist_used = _compute_mm3(micro_history)
            micro_source = "PROJECTED_MM3" if micro_val is not None else "MISSING"
            if micro_val is not None and micro_val < 0:
                micro_val = 0.0
                physical_constraint_applied = True

        # Verificação de restrições físicas sem mascaramento silencioso
        if macro_val is not None and micro_val is not None and micro_val > macro_val:
            if obs_macro is None and obs_micro is None:
                micro_val = macro_val
                physical_constraint_applied = True
                warnings.append("PROJECTED_MICRO_CLAMPED_TO_MACRO")
            else:
                inconsistent_physical = True
                raw_proj_macro = macro_val if obs_macro is None else None
                warnings.append("MICRO_EXCEEDS_MACRO_INCONSISTENCY")

        both_obs = obs_macro is not None and obs_micro is not None
        both_proj = obs_macro is None and obs_micro is None and macro_val is not None and micro_val is not None
        if macro_val is None or micro_val is None:
            data_type = "INSUFFICIENT_HISTORY"
            quality_status = "INSUFFICIENT_HISTORY"
            warnings.append("INSUFFICIENT_HISTORY")
        elif both_obs:
            data_type = "HISTORICAL_COMPLEMENT" if macro_source in ("HISTORICAL_COMPLEMENT", "HISTORICAL_IMPUTED") else "REALIZED"
            quality_status = "INCONSISTENT" if inconsistent_physical else "VALID"
        elif both_proj:
            data_type = "PROJECTED"
            hist_used = min(macro_hist_used, micro_hist_used)
            quality_status = "LOW_HISTORY_CONFIDENCE" if hist_used < 3 else "VALID"
            if hist_used < 3:
                warnings.append("LOW_HISTORY_CONFIDENCE")
        else:
            data_type = "MIXED"
            hist_used = macro_hist_used if obs_macro is None else micro_hist_used
            if inconsistent_physical:
                quality_status = "INCONSISTENT"
            elif hist_used < 3:
                quality_status = "LOW_HISTORY_CONFIDENCE"
                warnings.append("LOW_HISTORY_CONFIDENCE")
            else:
                quality_status = "VALID"

        hist_used_final = (
            3 if both_obs else (min(macro_hist_used, micro_hist_used) if both_proj else (macro_hist_used if obs_macro is None else micro_hist_used))
        )
        horizon_step = max(0, _month_diff(m, last_complete)) if last_complete is not None else max(0, _month_diff(m, last_any_realized))

        macro_history.append(obs_macro if (last_macro is not None and m <= last_macro) else macro_val)
        micro_history.append(obs_micro if (last_micro is not None and m <= last_micro) else micro_val)

        ipd_pct = _calculate_ipd_percent(macro_val, micro_val)
        loss_m3 = (macro_val - micro_val) if (macro_val is not None and micro_val is not None) else None

        timeline[m] = {
            "referenceMonth": m.strftime("%Y-%m-%d"),
            "ipdPercent": round(ipd_pct, 2) if ipd_pct is not None else None,
            "macroVolumeM3": round(macro_val, 2) if macro_val is not None else None,
            "microVolumeM3": round(micro_val, 2) if micro_val is not None else None,
            "lossVolumeM3": round(loss_m3, 2) if loss_m3 is not None else None,
            "rawProjectedMacroM3": round(raw_proj_macro, 2) if raw_proj_macro is not None else None,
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
    timeline = _build_eta_monthly_timeline(historical_df, target_ts, max_horizon=max_horizon)
    point = timeline.get(target_ts)
    if point is None:
        return {
            "etaId": sensor_id,
            "etaName": eta_name,
            "referenceMonth": target_ts.strftime("%Y-%m-%d"),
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
                "sufficientHistory": False,
                "qualityStatus": "INSUFFICIENT_HISTORY",
                "physicalConstraintApplied": False,
                "inconsistentPhysicalBalance": False,
                "warnings": ["INSUFFICIENT_HISTORY"],
            },
        }
    return {"etaId": sensor_id, "etaName": eta_name, **point}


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
        if pt and pt["macroVolumeM3"] is not None and pt["microVolumeM3"] is not None:
            macro_total += pt["macroVolumeM3"]
            micro_total += pt["microVolumeM3"]
            if pt["dataType"] in ("REALIZED", "HISTORICAL_COMPLEMENT"):
                realized_months += 1
            else:
                projected_months += 1
            breakdown.append(pt)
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

    all_months = pd.date_range(start=df["reference_month"].min(), end=max(target_end_month, df["reference_month"].max()), freq="MS")
    rows = {r["reference_month"]: r for _, r in df.iterrows()}
    hist: list[Optional[float]] = []
    out: dict[pd.Timestamp, dict[str, Any]] = {}

    for m in all_months:
        row = rows.get(m)
        obs = float(row["macro_m3"]) if row is not None and pd.notna(row.get("macro_m3")) and row["macro_m3"] > 0 else None
        if obs is not None:
            val, src, hist_used = obs, "OPERATIONAL_DB", 3
        else:
            val, hist_used = _compute_mm3(hist)
            src = "PROJECTED_MM3" if val is not None else "MISSING"
        hist.append(obs if m <= last_realized else val)
        out[m] = {
            "macroVolumeM3": round(val, 2) if val is not None else None,
            "macroSource": src,
            "historyMonthsUsed": hist_used,
            "lastRealizedMacroMonth": last_realized.strftime("%Y-%m-%d"),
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
    if macro_pt is None or macro_pt["macroVolumeM3"] is None:
        raise ValueError(f"Sem macromedição global válida ou histórico suficiente para {target_ts:%Y-%m}.")

    micro_total = 0.0
    represented = 0
    excluded = 0
    realized_etas = 0
    projected_etas = 0

    for sensor_id, df_eta in eta_micro_series_map.items():
        historical_eta = _filter_series_before(df_eta, target_ts)
        tl = _build_eta_monthly_timeline(historical_eta, target_ts, max_horizon=max_horizon)
        pt = tl.get(target_ts)
        if pt and pt["microVolumeM3"] is not None:
            micro_total += pt["microVolumeM3"]
            represented += 1
            if pt["microSource"] == "OPERATIONAL_DB":
                realized_etas += 1
            else:
                projected_etas += 1
        else:
            excluded += 1

    if represented == 0:
        raise ValueError(f"Nenhuma ETA com micromedição válida/projetável para {target_ts:%Y-%m}.")

    macro_val = macro_pt["macroVolumeM3"]
    ipd_pct = _calculate_ipd_percent(macro_val, micro_total)
    total_expected = len(eta_micro_series_map)
    coverage_type = "FULL_PANEL" if excluded == 0 else "PARTIAL_PANEL"
    warnings = []
    if coverage_type == "PARTIAL_PANEL":
        warnings.append(f"PARTIAL_ETA_COVERAGE_{represented}_OF_{total_expected}")
    if micro_total > macro_val:
        warnings.append("MICRO_EXCEEDS_MACRO_INCONSISTENCY")

    data_type = "REALIZED" if (macro_pt["macroSource"] == "OPERATIONAL_DB" and projected_etas == 0) else (
        "PROJECTED" if (macro_pt["macroSource"] == "PROJECTED_MM3" and realized_etas == 0) else "MIXED"
    )

    return {
        "referenceMonth": target_ts.strftime("%Y-%m-%d"),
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
        sid: _build_eta_monthly_timeline(_filter_series_before(df_eta, effective_cutoff), december, max_horizon=max_horizon)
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
        if not m_pt or m_pt["macroVolumeM3"] is None:
            missing_months += 1
            continue

        micro_m = 0.0
        rep = 0
        proj_etas = 0
        for sid, tl in eta_tls.items():
            pt = tl.get(ym)
            if pt and pt["microVolumeM3"] is not None:
                micro_m += pt["microVolumeM3"]
                rep += 1
                if pt["microSource"] == "PROJECTED_MM3":
                    proj_etas += 1

        if rep == 0:
            missing_months += 1
            continue

        mac_m = m_pt["macroVolumeM3"]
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
        monthly_breakdown.append({
            "referenceMonth": ym.strftime("%Y-%m-%d"),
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
