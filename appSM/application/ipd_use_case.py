"""
Casos de uso do pipeline de projeção e consolidação de IPD (MM3 Indireta).
"""

from __future__ import annotations

import json
import logging
from datetime import date
from typing import Callable
import pandas as pd

from appSM.domain.ipd import (
    IPD_CYCLE_DAY,
    MAX_HORIZON_MONTHS,
    projetar_ipd_anual_eta,
    projetar_ipd_anual_global,
    projetar_ipd_mensal_eta,
    projetar_ipd_mensal_global,
    projetar_ipd_periodo_eta,
    projetar_ipd_periodo_global,
    validar_periodo_ipd,
)
from appSM.domain.ipd_saneamento import ETA_SENSOR_MAPPING
from appSM.infrastructure.exceptions import DataNotFoundError
from appSM.infrastructure.ipd_historico_loader import (
    carregar_historico_planilha_saneado,
    mesclar_serie_eta,
)
from appSM.infrastructure.ipd_repository import (
    IpdRepository,
    _current_local_month_start,
    _to_local_month,
)
from appSM.application.exceptions import ConsumoNaoEncontrado

logger = logging.getLogger(__name__)


def _to_json(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _clean_float(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), 2)


def _format_month(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m")


def _serialize_eta_series(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    return [
        {
            "month": _format_month(row["reference_month"]),
            "macro_m3": _clean_float(row.get("macro_m3")),
            "micro_m3": _clean_float(row.get("micro_m3")),
            "macro_source": row.get("macro_source"),
            "micro_source": row.get("micro_source"),
        }
        for _, row in df.iterrows()
    ]


def _serialize_global_macro(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    return [
        {
            "month": _format_month(row["reference_month"]),
            "macro_m3": _clean_float(row.get("macro_m3")),
        }
        for _, row in df.iterrows()
    ]


def _serialize_eta_micro_map(eta_micro_map: dict[str, pd.DataFrame]) -> dict[str, list[dict]]:
    return {
        sensor_id: (
            []
            if df_eta.empty
            else [
                {
                    "month": _format_month(row["reference_month"]),
                    "micro_m3": _clean_float(row.get("micro_m3")),
                }
                for _, row in df_eta.iterrows()
            ]
        )
        for sensor_id, df_eta in eta_micro_map.items()
    }


class IpdUseCase:
    """Orquestra os cenários de IPD (Mensal/Anual/Período x ETA/Global)."""

    def __init__(
        self,
        ipd_repo: IpdRepository | None = None,
        current_month_provider: Callable[[], pd.Timestamp] | None = None,
    ):
        self.ipd_repo = ipd_repo or IpdRepository()
        self._current_month_provider = current_month_provider or _current_local_month_start

    def _current_month_start(self) -> pd.Timestamp:
        return pd.Timestamp(self._current_month_provider()).to_period("M").to_timestamp()

    def _monthly_history_window(self, target_date: date, months_back: int = 24) -> tuple[pd.Timestamp, pd.Timestamp]:
        target_ts = pd.Timestamp(target_date).to_period("M").to_timestamp()
        fim_exclusivo = min(target_ts, self._current_month_start())
        inicio = fim_exclusivo - pd.DateOffset(months=months_back)
        return inicio, fim_exclusivo

    def _annual_history_window(self, year: int, months_back: int = 30) -> tuple[pd.Timestamp, pd.Timestamp]:
        next_year_start = pd.Timestamp(year=year + 1, month=1, day=1)
        january_start = pd.Timestamp(year=year, month=1, day=1)
        fim_exclusivo = min(next_year_start, self._current_month_start())
        inicio = min(january_start, fim_exclusivo) - pd.DateOffset(months=months_back)
        return inicio, fim_exclusivo

    def _period_history_window(
        self, start_date: date, end_date: date, months_back: int = 30
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        _, _, start_month, end_month, _ = validar_periodo_ipd(start_date, end_date)
        next_after_end = end_month + pd.DateOffset(months=1)
        fim_exclusivo = min(next_after_end, self._current_month_start())
        inicio = min(start_month, fim_exclusivo) - pd.DateOffset(months=months_back)
        return inicio, fim_exclusivo

    def _resolve_eta_name(self, sensor_id: str) -> str:
        meta = self.ipd_repo.buscar_metadados_sensor(sensor_id)
        if meta and meta.get("nome"):
            return str(meta["nome"])
        mapped = ETA_SENSOR_MAPPING.get(sensor_id)
        if mapped:
            return mapped["eta_name"]
        return sensor_id

    def mensal_eta(self, sensor_id: str, reference_month: date) -> dict:
        inicio, fim = self._monthly_history_window(reference_month)
        eta_name = self._resolve_eta_name(sensor_id)
        db_macro = self.ipd_repo.buscar_macro_mensal_sensor(sensor_id, inicio, fim)
        db_micro = self.ipd_repo.buscar_micro_mensal_sensor(sensor_id, inicio, fim)
        hist_df = carregar_historico_planilha_saneado()
        serie = mesclar_serie_eta(db_macro, db_micro, hist_df, sensor_id)
        if not serie.empty:
            serie = serie.loc[serie["reference_month"] < fim].reset_index(drop=True)
        logger.info(
            "[IPD_MM3] event=input_data scenario=mensal_eta cycle_day=%d sensor_id=%s eta_name=%s reference_month=%s window=%s..%s db_macro_rows=%d db_micro_rows=%d merged_rows=%d series=%s",
            IPD_CYCLE_DAY,
            sensor_id,
            eta_name,
            reference_month,
            inicio.strftime("%Y-%m-%d"),
            fim.strftime("%Y-%m-%d"),
            len(db_macro),
            len(db_micro),
            len(serie),
            _to_json(_serialize_eta_series(serie)),
        )
        if serie.empty:
            raise ConsumoNaoEncontrado(f"Nenhum dado encontrado para o sensor {sensor_id}.")
        result = projetar_ipd_mensal_eta(serie, sensor_id, eta_name, reference_month, max_horizon=MAX_HORIZON_MONTHS)
        logger.info(
            "[IPD_MM3] event=projection_generated scenario=mensal_eta sensor_id=%s reference_month=%s projection=%s",
            sensor_id,
            reference_month,
            _to_json(result),
        )
        return result

    def anual_eta(self, sensor_id: str, year: int) -> dict:
        inicio, fim = self._annual_history_window(year, months_back=30)
        eta_name = self._resolve_eta_name(sensor_id)
        db_macro = self.ipd_repo.buscar_macro_mensal_sensor(sensor_id, inicio, fim)
        db_micro = self.ipd_repo.buscar_micro_mensal_sensor(sensor_id, inicio, fim)
        hist_df = carregar_historico_planilha_saneado()
        serie = mesclar_serie_eta(db_macro, db_micro, hist_df, sensor_id)
        if not serie.empty:
            serie = serie.loc[serie["reference_month"] < fim].reset_index(drop=True)
        logger.info(
            "[IPD_MM3] event=input_data scenario=anual_eta cycle_day=%d sensor_id=%s eta_name=%s year=%d window=%s..%s db_macro_rows=%d db_micro_rows=%d merged_rows=%d series=%s",
            IPD_CYCLE_DAY,
            sensor_id,
            eta_name,
            year,
            inicio.strftime("%Y-%m-%d"),
            fim.strftime("%Y-%m-%d"),
            len(db_macro),
            len(db_micro),
            len(serie),
            _to_json(_serialize_eta_series(serie)),
        )
        if serie.empty:
            raise ConsumoNaoEncontrado(f"Nenhum dado encontrado para o sensor {sensor_id}.")
        result = projetar_ipd_anual_eta(
            serie,
            sensor_id,
            eta_name,
            year,
            max_horizon=MAX_HORIZON_MONTHS,
            cutoff_month=fim,
        )
        logger.info(
            "[IPD_MM3] event=projection_generated scenario=anual_eta sensor_id=%s year=%d projection=%s",
            sensor_id,
            year,
            _to_json(result),
        )
        return result

    def periodo_eta(self, sensor_id: str, start_date: date, end_date: date) -> dict:
        inicio, fim = self._period_history_window(start_date, end_date, months_back=30)
        eta_name = self._resolve_eta_name(sensor_id)
        db_macro = self.ipd_repo.buscar_macro_mensal_sensor(sensor_id, inicio, fim)
        db_micro = self.ipd_repo.buscar_micro_mensal_sensor(sensor_id, inicio, fim)
        hist_df = carregar_historico_planilha_saneado()
        serie = mesclar_serie_eta(db_macro, db_micro, hist_df, sensor_id)
        if not serie.empty:
            serie = serie.loc[serie["reference_month"] < fim].reset_index(drop=True)
        logger.info(
            "[IPD_MM3] event=input_data scenario=periodo_eta cycle_day=%d sensor_id=%s eta_name=%s start_date=%s end_date=%s window=%s..%s db_macro_rows=%d db_micro_rows=%d merged_rows=%d series=%s",
            IPD_CYCLE_DAY,
            sensor_id,
            eta_name,
            start_date,
            end_date,
            inicio.strftime("%Y-%m-%d"),
            fim.strftime("%Y-%m-%d"),
            len(db_macro),
            len(db_micro),
            len(serie),
            _to_json(_serialize_eta_series(serie)),
        )
        if serie.empty:
            raise ConsumoNaoEncontrado(f"Nenhum dado encontrado para o sensor {sensor_id}.")
        result = projetar_ipd_periodo_eta(
            serie,
            sensor_id,
            eta_name,
            start_date,
            end_date,
            max_horizon=MAX_HORIZON_MONTHS,
            cutoff_month=fim,
        )
        logger.info(
            "[IPD_MM3] event=projection_generated scenario=periodo_eta sensor_id=%s start_date=%s end_date=%s projection=%s",
            sensor_id,
            start_date,
            end_date,
            _to_json(result),
        )
        return result

    def _build_unit_micro_series_map(
        self, unidade_id: int, recurso_id: int, inicio: pd.Timestamp, fim: pd.Timestamp
    ) -> dict[str, pd.DataFrame]:
        sensores = self.ipd_repo.buscar_sensores_unidade(unidade_id, recurso_id=recurso_id)
        micro_unit_df = self.ipd_repo.buscar_micro_mensal_unidade(unidade_id, inicio, fim, recurso_id=recurso_id)
        sensor_ids = {s["id"] for s in sensores}
        if not micro_unit_df.empty:
            sensor_ids.update(micro_unit_df["sensor_id"].unique().tolist())

        series_map: dict[str, pd.DataFrame] = {}
        for sid in sorted(sensor_ids):
            sub_micro = (
                micro_unit_df.loc[micro_unit_df["sensor_id"] == sid, ["reference_month", "micro_m3"]].copy()
                if not micro_unit_df.empty
                else pd.DataFrame(columns=["reference_month", "micro_m3"])
            )
            sub_micro["macro_m3"] = None
            sub_micro["macro_source"] = "MISSING"
            sub_micro["micro_source"] = "OPERATIONAL_DB"
            series_map[sid] = sub_micro
        return series_map

    def mensal_global(self, unidade_id: int, reference_month: date, recurso_id: int = 1) -> dict:
        inicio, fim = self._monthly_history_window(reference_month)
        try:
            global_macro = self.ipd_repo.buscar_macro_mensal_global(unidade_id, inicio, fim, recurso_id=recurso_id)
        except DataNotFoundError as exc:
            raise ConsumoNaoEncontrado(str(exc)) from exc
        eta_micro_map = self._build_unit_micro_series_map(unidade_id, recurso_id, inicio, fim)
        logger.info(
            "[IPD_MM3] event=input_data scenario=mensal_global cycle_day=%d unidade_id=%s recurso_id=%s reference_month=%s window=%s..%s global_macro_rows=%d eta_sensors_count=%d global_macro=%s eta_micro=%s",
            IPD_CYCLE_DAY,
            unidade_id,
            recurso_id,
            reference_month,
            inicio.strftime("%Y-%m-%d"),
            fim.strftime("%Y-%m-%d"),
            len(global_macro),
            len(eta_micro_map),
            _to_json(_serialize_global_macro(global_macro)),
            _to_json(_serialize_eta_micro_map(eta_micro_map)),
        )
        if not eta_micro_map:
            raise ConsumoNaoEncontrado(f"Nenhum sensor/micromedição encontrado para unidade {unidade_id}.")
        result = projetar_ipd_mensal_global(eta_micro_map, global_macro, reference_month, max_horizon=MAX_HORIZON_MONTHS)
        logger.info(
            "[IPD_MM3] event=projection_generated scenario=mensal_global unidade_id=%s recurso_id=%s reference_month=%s projection=%s",
            unidade_id,
            recurso_id,
            reference_month,
            _to_json(result),
        )
        return result

    def anual_global(self, unidade_id: int, year: int, recurso_id: int = 1) -> dict:
        inicio, fim = self._annual_history_window(year, months_back=30)
        try:
            global_macro = self.ipd_repo.buscar_macro_mensal_global(unidade_id, inicio, fim, recurso_id=recurso_id)
        except DataNotFoundError as exc:
            raise ConsumoNaoEncontrado(str(exc)) from exc
        eta_micro_map = self._build_unit_micro_series_map(unidade_id, recurso_id, inicio, fim)
        logger.info(
            "[IPD_MM3] event=input_data scenario=anual_global cycle_day=%d unidade_id=%s recurso_id=%s year=%d window=%s..%s global_macro_rows=%d eta_sensors_count=%d global_macro=%s eta_micro=%s",
            IPD_CYCLE_DAY,
            unidade_id,
            recurso_id,
            year,
            inicio.strftime("%Y-%m-%d"),
            fim.strftime("%Y-%m-%d"),
            len(global_macro),
            len(eta_micro_map),
            _to_json(_serialize_global_macro(global_macro)),
            _to_json(_serialize_eta_micro_map(eta_micro_map)),
        )
        if not eta_micro_map:
            raise ConsumoNaoEncontrado(f"Nenhum sensor/micromedição encontrado para unidade {unidade_id}.")
        result = projetar_ipd_anual_global(
            eta_micro_map,
            global_macro,
            year,
            max_horizon=MAX_HORIZON_MONTHS,
            cutoff_month=fim,
        )
        logger.info(
            "[IPD_MM3] event=projection_generated scenario=anual_global unidade_id=%s recurso_id=%s year=%d projection=%s",
            unidade_id,
            recurso_id,
            year,
            _to_json(result),
        )
        return result

    def periodo_global(
        self, unidade_id: int, start_date: date, end_date: date, recurso_id: int = 1
    ) -> dict:
        inicio, fim = self._period_history_window(start_date, end_date, months_back=30)
        try:
            global_macro = self.ipd_repo.buscar_macro_mensal_global(unidade_id, inicio, fim, recurso_id=recurso_id)
        except DataNotFoundError as exc:
            raise ConsumoNaoEncontrado(str(exc)) from exc
        eta_micro_map = self._build_unit_micro_series_map(unidade_id, recurso_id, inicio, fim)
        logger.info(
            "[IPD_MM3] event=input_data scenario=periodo_global cycle_day=%d unidade_id=%s recurso_id=%s start_date=%s end_date=%s window=%s..%s global_macro_rows=%d eta_sensors_count=%d global_macro=%s eta_micro=%s",
            IPD_CYCLE_DAY,
            unidade_id,
            recurso_id,
            start_date,
            end_date,
            inicio.strftime("%Y-%m-%d"),
            fim.strftime("%Y-%m-%d"),
            len(global_macro),
            len(eta_micro_map),
            _to_json(_serialize_global_macro(global_macro)),
            _to_json(_serialize_eta_micro_map(eta_micro_map)),
        )
        if not eta_micro_map:
            raise ConsumoNaoEncontrado(f"Nenhum sensor/micromedição encontrado para unidade {unidade_id}.")
        result = projetar_ipd_periodo_global(
            eta_micro_map,
            global_macro,
            start_date,
            end_date,
            max_horizon=MAX_HORIZON_MONTHS,
            cutoff_month=fim,
        )
        logger.info(
            "[IPD_MM3] event=projection_generated scenario=periodo_global unidade_id=%s recurso_id=%s start_date=%s end_date=%s projection=%s",
            unidade_id,
            recurso_id,
            start_date,
            end_date,
            _to_json(result),
        )
        return result
