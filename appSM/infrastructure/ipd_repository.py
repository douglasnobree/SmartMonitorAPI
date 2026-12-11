"""
Repositório read-only para extração de séries mensais de IPD (Macro, Micro e Metadados)
a partir do banco externo MySQL (SensorData, RelatorioDiarioUnidade, Sensor, MicroMeasurement).
"""

from __future__ import annotations

import logging
from typing import Optional
import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from zoneinfo import ZoneInfo
from decouple import config

from appSM.infrastructure.engine import get_engine
from appSM.infrastructure.exceptions import DataNotFoundError

logger = logging.getLogger(__name__)
REPORT_TIME_ZONE = ZoneInfo(config("REPORT_TIME_ZONE", default="America/Fortaleza"))
MIN_DAILY_COVERAGE_RATIO = 0.70


def _to_local_naive(series: pd.Series) -> pd.Series:
    """Converte timestamps (assumidos UTC se naive) para datetime local naive em REPORT_TIME_ZONE."""
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("UTC")
    return dt.dt.tz_convert(REPORT_TIME_ZONE).dt.tz_localize(None)


def _to_local_month(series: pd.Series) -> pd.Series:
    """Converte timestamps (assumidos UTC se naive) para início do mês em America/Fortaleza."""
    return _to_local_naive(series).dt.to_period("M").dt.to_timestamp()


def _filter_by_daily_coverage(
    agg_df: pd.DataFrame,
    min_ratio: float,
    context_label: str,
) -> pd.DataFrame:
    """Descarta meses cuja cobertura de dias válidos observados seja inferior a `min_ratio`."""
    if agg_df.empty:
        return pd.DataFrame(columns=["reference_month", "macro_m3"])

    days_in_month = agg_df["reference_month"].dt.days_in_month
    coverage_ratio = agg_df["observed_days"] / days_in_month
    below_mask = coverage_ratio < min_ratio
    for idx in agg_df.index[below_mask]:
        row = agg_df.loc[idx]
        dim = int(days_in_month.loc[idx])
        obs_days = int(row["observed_days"])
        ratio = float(coverage_ratio.loc[idx])
        logger.warning(
            "[IPD_COVERAGE] Mês descartado por cobertura diária insuficiente (%s): "
            "mes=%s dias_observados=%d/%d (%.1f%% < %.1f%%).",
            context_label,
            row["reference_month"].strftime("%Y-%m"),
            obs_days,
            dim,
            ratio * 100.0,
            min_ratio * 100.0,
        )

    valid = agg_df.loc[~below_mask, ["reference_month", "macro_m3"]].reset_index(drop=True)
    return valid


def _current_local_month_start() -> pd.Timestamp:
    """Retorna o primeiro dia do mês corrente no fuso `REPORT_TIME_ZONE`."""
    return pd.Timestamp.now(tz=REPORT_TIME_ZONE).tz_localize(None).to_period("M").to_timestamp()


def _local_month_to_utc_naive(ts: pd.Timestamp) -> pd.Timestamp:
    """Converte um timestamp local (assumido `REPORT_TIME_ZONE` se naive) para UTC naive."""
    localized = ts.tz_localize(REPORT_TIME_ZONE) if ts.tzinfo is None else ts.tz_convert(REPORT_TIME_ZONE)
    return localized.tz_convert("UTC").tz_localize(None)


class IpdRepository:
    """Acesso read-only às tabelas de macromedição, micromedição e sensores para o pipeline IPD."""

    def __init__(self, engine=None, min_daily_coverage: float = MIN_DAILY_COVERAGE_RATIO):
        self._engine = engine or get_engine()
        self._min_daily_coverage = min_daily_coverage

    def buscar_metadados_sensor(self, sensor_id: str) -> Optional[dict]:
        """Consulta metadados do sensor na tabela Sensor (com cache TTL 5 min)."""
        from django.core.cache import cache

        cache_key = f"ipd:sensor_meta:{sensor_id}"
        if (cached := cache.get(cache_key)) is not None:
            return cached

        query = text(
            """
            SELECT id, nome, idDispositivo, unidade_id, recurso_id, ativo
            FROM Sensor
            WHERE id = :sensor_id
            LIMIT 1
            """
        )
        try:
            with self._engine.connect() as conn:
                row = conn.execute(query, {"sensor_id": sensor_id}).fetchone()
        except SQLAlchemyError as exc:
            logger.exception("Erro ao consultar Sensor %s: %s", sensor_id, exc)
            raise RuntimeError("Erro ao consultar banco externo") from exc

        if row is None:
            return None

        meta = dict(row._mapping)
        cache.set(cache_key, meta, timeout=300)
        return meta

    def buscar_sensores_unidade(self, unidade_id: int, recurso_id: int = 1) -> list[dict]:
        """Lista sensores ativos da unidade/recurso para consolidação global."""
        from django.core.cache import cache

        cache_key = f"ipd:unit_sensors:{unidade_id}:{recurso_id}"
        if (cached := cache.get(cache_key)) is not None:
            return cached

        query = text(
            """
            SELECT id, nome, idDispositivo, unidade_id, recurso_id
            FROM Sensor
            WHERE unidade_id = :unidade_id
              AND recurso_id = :recurso_id
              AND ativo = 1
            """
        )
        try:
            with self._engine.connect() as conn:
                rows = conn.execute(query, {"unidade_id": unidade_id, "recurso_id": recurso_id}).fetchall()
        except SQLAlchemyError as exc:
            logger.exception("Erro ao listar sensores da unidade %s: %s", unidade_id, exc)
            raise RuntimeError("Erro ao consultar banco externo") from exc

        sensores = [dict(r._mapping) for r in rows]
        cache.set(cache_key, sensores, timeout=300)
        return sensores

    def buscar_macro_mensal_sensor(self, sensor_id: str, inicio: pd.Timestamp, fim_exclusivo: pd.Timestamp) -> pd.DataFrame:
        """Agrega leituras de SensorData por mês em America/Fortaleza (filtrando valor >= 0 e cobertura >= min_daily_coverage)."""
        from django.core.cache import cache

        cache_key = f"ipd:macro_sensor:{sensor_id}:{inicio:%Y-%m-%d}:{fim_exclusivo:%Y-%m-%d}:{self._min_daily_coverage:.2f}"
        if (cached := cache.get(cache_key)) is not None:
            return cached

        query = text(
            """
            SELECT data_leitura AS Data, valor AS Valor
            FROM SensorData
            WHERE sensor_id = :sensor_id
              AND data_leitura >= :inicio
              AND data_leitura < :fim
              AND valor >= 0
            ORDER BY data_leitura ASC
            """
        )
        df = self._read_sql(query, {
            "sensor_id": sensor_id,
            "inicio": _local_month_to_utc_naive(inicio).to_pydatetime(),
            "fim": _local_month_to_utc_naive(fim_exclusivo).to_pydatetime(),
        })
        if df.empty:
            return pd.DataFrame(columns=["reference_month", "macro_m3"])

        df["Valor"] = pd.to_numeric(df["Valor"], errors="coerce")
        df["local_dt"] = _to_local_naive(df["Data"])
        df = df.dropna(subset=["local_dt", "Valor"])
        df = df.drop_duplicates(subset=["Data"], keep="last")
        df["local_day"] = df["local_dt"].dt.normalize()
        df["reference_month"] = df["local_dt"].dt.to_period("M").dt.to_timestamp()
        agg = (
            df.groupby("reference_month", as_index=False)
            .agg(macro_m3=("Valor", "sum"), observed_days=("local_day", "nunique"))
        )
        agg = agg.loc[(agg["reference_month"] >= inicio) & (agg["reference_month"] < fim_exclusivo)].reset_index(drop=True)
        agg = _filter_by_daily_coverage(agg, self._min_daily_coverage, f"sensor={sensor_id}")
        cache.set(cache_key, agg, timeout=300)
        return agg

    def buscar_macro_mensal_global(
        self, unidade_id: int, inicio: pd.Timestamp, fim_exclusivo: pd.Timestamp, recurso_id: int = 1
    ) -> pd.DataFrame:
        """Agrega RelatorioDiarioUnidade (valor_entrada) por mês para a unidade SISAR (datas locais)."""
        from django.core.cache import cache

        cache_key = f"ipd:macro_global:{unidade_id}:{recurso_id}:{inicio:%Y-%m-%d}:{fim_exclusivo:%Y-%m-%d}:{self._min_daily_coverage:.2f}"
        if (cached := cache.get(cache_key)) is not None:
            return cached

        query = text(
            """
            SELECT data AS Data, valor_entrada AS Valor
            FROM RelatorioDiarioUnidade
            WHERE id_unidade = :unidade_id
              AND recurso_id = :recurso_id
              AND data >= :inicio
              AND data < :fim
              AND valor_entrada >= 0
            ORDER BY data ASC
            """
        )
        df = self._read_sql(query, {
            "unidade_id": unidade_id,
            "recurso_id": recurso_id,
            "inicio": inicio.to_pydatetime(),
            "fim": fim_exclusivo.to_pydatetime(),
        })
        if df.empty:
            raise DataNotFoundError("Nenhum registro de macromedicao global encontrado em RelatorioDiarioUnidade.")

        dt = pd.to_datetime(df["Data"], errors="coerce")
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert(REPORT_TIME_ZONE).dt.tz_localize(None)
        df["local_day"] = dt.dt.normalize()
        df["reference_month"] = dt.dt.to_period("M").dt.to_timestamp()
        df["Valor"] = pd.to_numeric(df["Valor"], errors="coerce")
        df = df.dropna(subset=["local_day", "reference_month", "Valor"])
        # Proteção contra eventual duplicidade diária antes da soma mensal
        df = df.drop_duplicates(subset=["local_day"], keep="last")
        agg = (
            df.groupby("reference_month", as_index=False)
            .agg(macro_m3=("Valor", "sum"), observed_days=("local_day", "nunique"))
        )
        agg = agg.loc[(agg["reference_month"] >= inicio) & (agg["reference_month"] < fim_exclusivo)].reset_index(drop=True)
        agg = _filter_by_daily_coverage(agg, self._min_daily_coverage, f"unidade={unidade_id}")
        if agg.empty:
            raise DataNotFoundError("Nenhum registro de macromedicao global encontrado em RelatorioDiarioUnidade.")
        cache.set(cache_key, agg, timeout=300)
        return agg

    def buscar_micro_mensal_sensor(self, sensor_id: str, inicio: pd.Timestamp, fim_exclusivo: pd.Timestamp) -> pd.DataFrame:
        """Busca micromedição mensal em MicroMeasurement associada via Sensor.idDispositivo."""
        from django.core.cache import cache

        cache_key = f"ipd:micro_sensor:{sensor_id}:{inicio:%Y-%m-%d}:{fim_exclusivo:%Y-%m-%d}"
        if (cached := cache.get(cache_key)) is not None:
            return cached

        query = text(
            """
            SELECT m.id, m.deviceId, m.periodStart, m.volumeM3, m.updatedAt
            FROM MicroMeasurement m
            INNER JOIN Sensor s ON m.deviceId = s.idDispositivo
            WHERE s.id = :sensor_id
              AND m.periodStart >= :inicio
              AND m.periodStart < :fim
              AND m.volumeM3 IS NOT NULL
              AND m.volumeM3 > 0
            ORDER BY m.periodStart ASC, m.updatedAt ASC, m.id ASC
            """
        )
        df = self._read_sql(query, {
            "sensor_id": sensor_id,
            "inicio": inicio.date(),
            "fim": fim_exclusivo.date(),
        })
        if df.empty:
            return pd.DataFrame(columns=["reference_month", "micro_m3"])

        df["reference_month"] = pd.to_datetime(df["periodStart"]).dt.to_period("M").dt.to_timestamp()
        df["volumeM3"] = pd.to_numeric(df["volumeM3"], errors="coerce")
        df = df.dropna(subset=["reference_month", "volumeM3"])
        df = df.loc[df["volumeM3"] > 0]
        df = df.drop_duplicates(subset=["deviceId", "reference_month"], keep="last")
        agg = df[["reference_month", "volumeM3"]].rename(columns={"volumeM3": "micro_m3"}).reset_index(drop=True)
        agg = agg.loc[(agg["reference_month"] >= inicio) & (agg["reference_month"] < fim_exclusivo)].reset_index(drop=True)
        cache.set(cache_key, agg, timeout=300)
        return agg

    def buscar_micro_mensal_unidade(
        self, unidade_id: int, inicio: pd.Timestamp, fim_exclusivo: pd.Timestamp, recurso_id: int = 1
    ) -> pd.DataFrame:
        """Busca micromedição mensal por sensor ativo da unidade para consolidação global."""
        from django.core.cache import cache

        cache_key = f"ipd:micro_unidade:{unidade_id}:{recurso_id}:{inicio:%Y-%m-%d}:{fim_exclusivo:%Y-%m-%d}"
        if (cached := cache.get(cache_key)) is not None:
            return cached

        query = text(
            """
            SELECT s.id AS sensor_id, m.deviceId, m.periodStart, m.volumeM3, m.updatedAt, m.id
            FROM MicroMeasurement m
            INNER JOIN Sensor s ON m.deviceId = s.idDispositivo
            WHERE s.unidade_id = :unidade_id
              AND s.recurso_id = :recurso_id
              AND s.ativo = 1
              AND m.periodStart >= :inicio
              AND m.periodStart < :fim
              AND m.volumeM3 IS NOT NULL
              AND m.volumeM3 > 0
            ORDER BY s.id ASC, m.periodStart ASC, m.updatedAt ASC, m.id ASC
            """
        )
        df = self._read_sql(query, {
            "unidade_id": unidade_id,
            "recurso_id": recurso_id,
            "inicio": inicio.date(),
            "fim": fim_exclusivo.date(),
        })
        if df.empty:
            return pd.DataFrame(columns=["sensor_id", "reference_month", "micro_m3"])

        df["reference_month"] = pd.to_datetime(df["periodStart"]).dt.to_period("M").dt.to_timestamp()
        df["volumeM3"] = pd.to_numeric(df["volumeM3"], errors="coerce")
        df = df.dropna(subset=["sensor_id", "reference_month", "volumeM3"])
        df = df.loc[df["volumeM3"] > 0]
        df = df.drop_duplicates(subset=["sensor_id", "deviceId", "reference_month"], keep="last")
        agg = df[["sensor_id", "reference_month", "volumeM3"]].rename(columns={"volumeM3": "micro_m3"}).reset_index(drop=True)
        agg = agg.loc[(agg["reference_month"] >= inicio) & (agg["reference_month"] < fim_exclusivo)].reset_index(drop=True)
        cache.set(cache_key, agg, timeout=300)
        return agg

    def _read_sql(self, query, params: dict) -> pd.DataFrame:
        try:
            return pd.read_sql_query(query, self._engine, params=params)
        except SQLAlchemyError as exc:
            logger.exception("Erro ao consultar banco externo IPD: %s", exc)
            raise RuntimeError("Erro ao consultar banco externo") from exc
