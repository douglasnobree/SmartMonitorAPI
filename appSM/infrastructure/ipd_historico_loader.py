"""
Carregador transitório da planilha histórica IPD_2025_2026_por_macromedidor.xlsx
e consolidador de precedência (Banco Operacional > Planilha Histórica).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
import pandas as pd
from decouple import config
from django.conf import settings

from appSM.domain.ipd_saneamento import (
    resolve_sensor_id_from_planilha,
    sanear_historico_macromedicao,
)

logger = logging.getLogger(__name__)


def _default_excel_path() -> Path:
    default_rel = Path(settings.BASE_DIR) / "appSM" / "infrastructure" / "data" / "IPD_2025_2026_por_macromedidor.xlsx"
    return Path(config("IPD_HISTORICAL_EXCEL_PATH", default=str(default_rel)))


def carregar_historico_planilha_saneado(excel_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Carrega em cache a aba `Base consolidada` da planilha transitória, aplica o módulo
    de saneamento da Fase 1 e retorna apenas registros mapeados para sensor_id oficial.
    """
    use_fallback = config("USE_HISTORICAL_EXCEL_FALLBACK", default=True, cast=bool)
    if not use_fallback:
        return sanear_historico_macromedicao(pd.DataFrame())

    path = excel_path or _default_excel_path()
    if not path.exists():
        logger.warning("Planilha histórica IPD não encontrada em %s; operando apenas com banco.", path)
        return sanear_historico_macromedicao(pd.DataFrame())

    from django.core.cache import cache

    cache_key = f"ipd:excel_saneado:{path}"
    if (cached := cache.get(cache_key)) is not None:
        return cached

    df_excel = pd.read_excel(path, sheet_name="Base consolidada")
    col_map = {c.strip(): c for c in df_excel.columns}
    eta_col = col_map.get("Macromedidor") or col_map.get("ETA")
    mes_col = col_map.get("Mês/Ano") or col_map.get("Mes/Ano") or col_map.get("Referência")
    macro_col = col_map.get("Macromedição (m³)") or col_map.get("Macro") or col_map.get("Macromedição")
    status_col = col_map.get("Status_Macro")
    ocorr_col = col_map.get("Ocorrência") or col_map.get("Ocorrencia")

    if not eta_col or not mes_col or not macro_col:
        logger.warning("Colunas esperadas não encontradas na planilha %s.", path)
        return sanear_historico_macromedicao(pd.DataFrame())

    raw = pd.DataFrame({
        "sensor_id": df_excel[eta_col].map(resolve_sensor_id_from_planilha),
        "reference_month": df_excel[mes_col],
        "macro_original": df_excel[macro_col],
        "status_planilha": df_excel[status_col] if status_col else "",
        "ocorrencia": df_excel[ocorr_col] if ocorr_col else "",
    })
    saneado = sanear_historico_macromedicao(raw)
    cache.set(cache_key, saneado, timeout=3600)
    return saneado


def mesclar_serie_eta(
    db_macro_df: pd.DataFrame,
    db_micro_df: pd.DataFrame,
    hist_macro_df: pd.DataFrame,
    sensor_id: str,
) -> pd.DataFrame:
    """
    Mescla séries do banco (Macro SensorData + Micro MicroMeasurement) com o histórico
    saneado da planilha para o `sensor_id`, aplicando precedência: Banco > Planilha.
    """
    hist_sensor = (
        hist_macro_df.loc[hist_macro_df["sensor_id"] == sensor_id, ["reference_month", "macro_tratada", "data_origin"]]
        .rename(columns={"macro_tratada": "macro_hist", "data_origin": "hist_origin"})
        if not hist_macro_df.empty
        else pd.DataFrame(columns=["reference_month", "macro_hist", "hist_origin"])
    )

    db_mac = (
        db_macro_df.reindex(columns=["reference_month", "macro_m3", "excesso_macro_m3"]).rename(columns={"macro_m3": "macro_db"})
        if not db_macro_df.empty
        else pd.DataFrame(columns=["reference_month", "macro_db", "excesso_macro_m3"])
    )
    db_mic = (
        db_micro_df[["reference_month", "micro_m3"]].rename(columns={"micro_m3": "micro_db"})
        if not db_micro_df.empty
        else pd.DataFrame(columns=["reference_month", "micro_db"])
    )

    merged = pd.merge(db_mac, hist_sensor, on="reference_month", how="outer")
    merged = pd.merge(merged, db_mic, on="reference_month", how="outer")

    if merged.empty:
        return pd.DataFrame(columns=["reference_month", "macro_m3", "micro_m3", "macro_source", "micro_source"])

    macro_vals = []
    macro_sources = []
    for _, row in merged.iterrows():
        m_db = row.get("macro_db")
        m_hist = row.get("macro_hist")
        has_db = pd.notna(m_db) and float(m_db) > 0
        has_hist = pd.notna(m_hist) and float(m_hist) > 0

        if has_db and has_hist:
            diff_pct = abs(float(m_db) - float(m_hist)) / float(m_hist)
            if diff_pct > 0.01:
                logger.warning(
                    "Divergência >1%% entre banco e planilha para sensor=%s mes=%s (db=%.2f, hist=%.2f).",
                    sensor_id,
                    row["reference_month"],
                    float(m_db),
                    float(m_hist),
                )
        if has_db:
            macro_vals.append(float(m_db))
            macro_sources.append("OPERATIONAL_DB")
        elif has_hist:
            macro_vals.append(float(m_hist))
            macro_sources.append(str(row.get("hist_origin") or "HISTORICAL_COMPLEMENT"))
        else:
            macro_vals.append(None)
            macro_sources.append("MISSING")

    merged["macro_m3"] = macro_vals
    merged["macro_source"] = macro_sources
    merged["micro_m3"] = merged["micro_db"].where(merged["micro_db"].notna() & (merged["micro_db"] > 0), None)
    merged["micro_source"] = merged["micro_m3"].apply(lambda v: "OPERATIONAL_DB" if pd.notna(v) else "MISSING")

    return merged[["reference_month", "macro_m3", "excesso_macro_m3", "micro_m3", "macro_source", "micro_source"]].sort_values("reference_month").reset_index(drop=True)
