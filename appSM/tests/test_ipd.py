"""
Testes unitários, de integração e de API para o pipeline IPD (MM3 Indireta).
"""

from datetime import date
from unittest.mock import MagicMock, patch
import pandas as pd
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import SimpleTestCase
from django.urls import reverse
from rest_framework.test import APITestCase

from appSM.application.exceptions import ConsumoNaoEncontrado
from appSM.application.ipd_use_case import IpdUseCase
from appSM.domain.ipd import (
    HorizonExceededError,
    projetar_ipd_anual_eta,
    projetar_ipd_anual_global,
    projetar_ipd_mensal_eta,
    projetar_ipd_mensal_global,
    projetar_ipd_periodo_eta,
    projetar_ipd_periodo_global,
    validar_periodo_ipd,
)
from appSM.domain.ipd_saneamento import (
    resolve_sensor_id_from_planilha,
    sanear_historico_macromedicao,
)
from appSM.domain.outliers import tratar_outliers_modified_zscore
from appSM.infrastructure.exceptions import DataNotFoundError
from appSM.infrastructure.ipd_historico_loader import mesclar_serie_eta
from appSM.infrastructure.ipd_repository import IpdRepository


class IpdSaneamentoTests(SimpleTestCase):
    def test_sanear_preserva_imputado_historico_e_invalida_negativos(self):
        raw = pd.DataFrame([
            {
                "sensor_id": "2AyVAYXTf69",
                "reference_month": "2026-07-01",
                "macro_original": -10.0,
                "status_planilha": "",
                "ocorrencia": "",
            },
            {
                "sensor_id": "2AyVAYXTf69",
                "reference_month": "2026-08-01",
                "macro_original": 1200.0,
                "status_planilha": "IMPUTADO_HISTORICO",
                "ocorrencia": "905",
            },
        ])
        saneado = sanear_historico_macromedicao(raw)
        self.assertTrue(pd.isna(saneado.loc[0, "macro_tratada"]))
        self.assertEqual(saneado.loc[0, "status_macro"], "INVALIDO_NEGATIVO_OU_ZERO")
        self.assertEqual(saneado.loc[1, "macro_tratada"], 1200.0)
        self.assertEqual(saneado.loc[1, "status_macro"], "IMPUTADO_HISTORICO")
        self.assertEqual(saneado.loc[1, "regra_aplicada"], "PRESERVAR_IMPUTADO_HISTORICO_905")

    def test_mapeamento_nao_presume_pitombeira_ou_sitio_poro(self):
        self.assertEqual(resolve_sensor_id_from_planilha("04 - SANTA TEREZA"), "2AyVAYXTf69")
        self.assertIsNone(resolve_sensor_id_from_planilha("98 - PITOMBEIRA I"))
        self.assertIsNone(resolve_sensor_id_from_planilha("99 - PITOMBEIRA II"))


class IpdDomainMm3Tests(SimpleTestCase):
    def _sample_series(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"reference_month": "2026-06-01", "macro_m3": 1000.0, "micro_m3": 600.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-07-01", "macro_m3": None, "micro_m3": 650.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-08-01", "macro_m3": 1200.0, "micro_m3": 700.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
        ])

    def test_mm3_alternativa_2_exclui_invalido_sem_ffill(self):
        # Em 2026-07, macro foi None; para 2026-09 (h=1), janela [1000, None, 1200] -> média 1100.0
        # Micro janela [600, 650, 700] -> média 650.0 -> IPD = (1100 - 650) / 1100 = 40.91%
        res = projetar_ipd_mensal_eta(self._sample_series(), "2AyVAYXTf69", "04 - SANTA TEREZA", date(2026, 9, 1))
        self.assertEqual(res["macroVolumeM3"], 1100.0)
        self.assertEqual(res["microVolumeM3"], 650.0)
        self.assertEqual(res["ipdPercent"], 40.91)
        self.assertEqual(res["dataType"], "PROJECTED")
        self.assertEqual(res["quality"]["historyMonthsUsed"], 2)
        self.assertIn("LOW_HISTORY_CONFIDENCE", res["quality"]["warnings"])

    def test_horizonte_maior_que_3_meses_lanca_erro(self):
        with self.assertRaises(HorizonExceededError):
            projetar_ipd_mensal_eta(self._sample_series(), "2AyVAYXTf69", "04 - SANTA TEREZA", date(2026, 12, 1))

    def test_ano_futuro_integral_rejeitado_por_limite_de_horizonte(self):
        with self.assertRaises(HorizonExceededError):
            projetar_ipd_anual_eta(self._sample_series(), "2AyVAYXTf69", "04 - SANTA TEREZA", 2027)

    def test_inconsistencia_fisica_nao_mascara_ipd_zero(self):
        df = pd.DataFrame([
            {"reference_month": "2026-06-01", "macro_m3": 1000.0, "micro_m3": 600.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-07-01", "macro_m3": 1000.0, "micro_m3": 600.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-08-01", "macro_m3": 1000.0, "micro_m3": 600.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 1200.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
        ])
        anual = projetar_ipd_anual_eta(df, "2AyVAYXTf69", "04 - SANTA TEREZA", 2026, cutoff_month=date(2026, 10, 1))
        sep = next(item for item in anual["monthlyBreakdown"] if item["referenceMonth"] == "2026-09-01")
        self.assertEqual(sep["macroVolumeM3"], 1000.0)
        self.assertEqual(sep["microVolumeM3"], 1200.0)
        self.assertTrue(sep["quality"]["inconsistentPhysicalBalance"])
        self.assertIn("MICRO_EXCEEDS_MACRO_INCONSISTENCY", sep["quality"]["warnings"])

    def test_mensal_eta_ignora_macro_parcial_do_mes_referencia_e_projeta_ambos(self):
        df = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 18000.0, "micro_m3": 10000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-10-01", "macro_m3": 18500.0, "micro_m3": 10200.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-11-01", "macro_m3": 19000.0, "micro_m3": 10780.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-12-01", "macro_m3": 3261.4, "micro_m3": None, "macro_source": "OPERATIONAL_DB", "micro_source": "MISSING"},
        ])
        res = projetar_ipd_mensal_eta(df, "2AyVAYXTf69", "Santa Tereza", date(2026, 12, 8))
        self.assertEqual(res["referenceMonth"], "2026-12-01")
        self.assertEqual(res["dataType"], "PROJECTED")
        self.assertEqual(res["macroSource"], "PROJECTED_MM3")
        self.assertEqual(res["microSource"], "PROJECTED_MM3")
        self.assertEqual(res["availability"]["lastRealizedMacroMonth"], "2026-11-01")
        self.assertEqual(res["availability"]["lastRealizedMicroMonth"], "2026-11-01")
        self.assertGreater(res["ipdPercent"], 0)
        self.assertFalse(res["quality"]["inconsistentPhysicalBalance"])

    def test_mensal_eta_mes_passado_usa_somente_historico_anterior(self):
        df = pd.DataFrame([
            {"reference_month": "2026-07-01", "macro_m3": 15000.0, "micro_m3": 9000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-08-01", "macro_m3": 16000.0, "micro_m3": 9500.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-09-01", "macro_m3": 17000.0, "micro_m3": 10000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-10-01", "macro_m3": 30000.0, "micro_m3": 18000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-11-01", "macro_m3": 31000.0, "micro_m3": 18500.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
        ])
        res = projetar_ipd_mensal_eta(df, "2AyVAYXTf69", "Santa Tereza", date(2026, 10, 15))
        self.assertEqual(res["dataType"], "PROJECTED")
        self.assertEqual(res["macroVolumeM3"], 16000.0)
        self.assertEqual(res["microVolumeM3"], 9500.0)
        self.assertEqual(res["availability"]["lastRealizedMacroMonth"], "2026-09-01")

    def test_mensal_global_ignora_macro_parcial_do_mes_referencia_e_projeta_ambos(self):
        global_macro = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 5000.0},
            {"reference_month": "2026-10-01", "macro_m3": 5200.0},
            {"reference_month": "2026-11-01", "macro_m3": 5400.0},
            {"reference_month": "2026-12-01", "macro_m3": 900.0},
        ])
        eta_map = {
            "s1": pd.DataFrame([
                {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 1500.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-10-01", "macro_m3": None, "micro_m3": 1600.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-11-01", "macro_m3": None, "micro_m3": 1700.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-12-01", "macro_m3": None, "micro_m3": 200.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
            ]),
        }
        mensal = projetar_ipd_mensal_global(eta_map, global_macro, date(2026, 12, 8))
        self.assertEqual(mensal["dataType"], "PROJECTED")
        self.assertEqual(mensal["macroSource"], "PROJECTED_MM3")
        self.assertEqual(mensal["macroVolumeM3"], 5200.0)
        self.assertEqual(mensal["microVolumeM3"], 1600.0)
        self.assertEqual(mensal["realizedEtasCount"], 0)
        self.assertEqual(mensal["projectedEtasCount"], 1)

    def test_anual_eta_e_global_excluem_mes_corrente_incompleto_via_cutoff(self):
        df_eta = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 10000.0, "micro_m3": 6000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-10-01", "macro_m3": 11000.0, "micro_m3": 6500.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-11-01", "macro_m3": 12000.0, "micro_m3": 7000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-12-01", "macro_m3": 1500.0, "micro_m3": None, "macro_source": "OPERATIONAL_DB", "micro_source": "MISSING"},
        ])
        anual_eta = projetar_ipd_anual_eta(df_eta, "2AyVAYXTf69", "Santa Tereza", 2026, cutoff_month=date(2026, 12, 1))
        dec_eta = next(item for item in anual_eta["monthlyBreakdown"] if item["referenceMonth"] == "2026-12-01")
        self.assertEqual(dec_eta["dataType"], "PROJECTED")
        self.assertEqual(dec_eta["macroVolumeM3"], 11000.0)
        self.assertEqual(dec_eta["microVolumeM3"], 6500.0)

        global_macro = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 20000.0},
            {"reference_month": "2026-10-01", "macro_m3": 21000.0},
            {"reference_month": "2026-11-01", "macro_m3": 22000.0},
            {"reference_month": "2026-12-01", "macro_m3": 3000.0},
        ])
        eta_map = {
            "s1": pd.DataFrame([
                {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 6000.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-10-01", "macro_m3": None, "micro_m3": 6500.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-11-01", "macro_m3": None, "micro_m3": 7000.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-12-01", "macro_m3": None, "micro_m3": 500.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
            ]),
        }
        anual_global = projetar_ipd_anual_global(eta_map, global_macro, 2026, cutoff_month=date(2026, 12, 1))
        dec_global = next(item for item in anual_global["monthlyBreakdown"] if item["referenceMonth"] == "2026-12-01")
        self.assertEqual(dec_global["macroVolumeM3"], 21000.0)
        self.assertEqual(dec_global["microVolumeM3"], 6500.0)
        self.assertEqual(anual_global["operationalPeriod"]["realizedMonths"], 3)
        self.assertEqual(anual_global["operationalPeriod"]["projectedMonths"], 1)

    def test_global_mensal_e_anual_com_relatorio_diario_unidade(self):
        global_macro = pd.DataFrame([
            {"reference_month": "2026-07-01", "macro_m3": 5000.0},
            {"reference_month": "2026-08-01", "macro_m3": 5200.0},
            {"reference_month": "2026-09-01", "macro_m3": 5400.0},
        ])
        eta_map = {
            "s1": pd.DataFrame([
                {"reference_month": "2026-07-01", "macro_m3": None, "micro_m3": 1500.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-08-01", "macro_m3": None, "micro_m3": 1600.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
                {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 1700.0, "macro_source": "MISSING", "micro_source": "OPERATIONAL_DB"},
            ]),
            "s2": pd.DataFrame(columns=["reference_month", "macro_m3", "micro_m3"]),
        }
        mensal = projetar_ipd_mensal_global(eta_map, global_macro, date(2026, 10, 1))
        self.assertEqual(mensal["macroVolumeM3"], 5200.0)
        self.assertEqual(mensal["microVolumeM3"], 1600.0)
        self.assertEqual(mensal["coverageType"], "PARTIAL_PANEL")
        self.assertEqual(mensal["representedEtasCount"], 1)
        self.assertEqual(mensal["excludedEtasCount"], 1)

        anual = projetar_ipd_anual_global(eta_map, global_macro, 2026)
        self.assertEqual(anual["indicatorNature"], "MANAGEMENT_ESTIMATE")
        self.assertEqual(anual["operationalPeriod"]["realizedMonths"], 3)
        self.assertEqual(anual["operationalPeriod"]["projectedMonths"], 3)

    def test_f01_modified_zscore_trata_outliers_sem_mutar_e_substitui_por_mediana_na_mm3(self):
        df = pd.DataFrame([
            {"reference_month": "2026-06-01", "macro_m3": 1000.0, "micro_m3": 600.0},
            {"reference_month": "2026-07-01", "macro_m3": 1020.0, "micro_m3": 610.0},
            {"reference_month": "2026-08-01", "macro_m3": 980.0, "micro_m3": 590.0},
            {"reference_month": "2026-09-01", "macro_m3": 1010.0, "micro_m3": 605.0},
            {"reference_month": "2026-10-01", "macro_m3": 990.0, "micro_m3": 595.0},
            {"reference_month": "2026-11-01", "macro_m3": 5000.0, "micro_m3": 3000.0},
        ])
        df_copy = df.copy()
        treated, mask = tratar_outliers_modified_zscore(df, coluna="macro_m3", limiar=3.5)
        self.assertEqual(df.loc[5, "macro_m3"], 5000.0)  # original não mutado
        self.assertTrue(bool(mask.loc[5]))
        self.assertEqual(treated.loc[5, "macro_m3"], 1000.0)  # mediana dos não-outliers

        # Na projeção ETA para 2026-12, MM3 usa mediana (1000.0 para macro e 600.0 para micro)
        res = projetar_ipd_mensal_eta(df_copy, "2AyVAYXTf69", "Santa Tereza", date(2026, 12, 1))
        # Janela [2026-09, 2026-10, 2026-11(mediana)] = [1010, 990, 1000] -> 1000.0
        # Micro janela = [605, 595, 600] -> 600.0
        self.assertEqual(res["macroVolumeM3"], 1000.0)
        self.assertEqual(res["microVolumeM3"], 600.0)
        self.assertIn("OUTLIER_ADJUSTED_HISTORY_USED", res["quality"]["warnings"])

        # Em mês realizado, valor observado real é preservado com alerta de outlier
        anual = projetar_ipd_anual_eta(df_copy, "2AyVAYXTf69", "Santa Tereza", 2026, cutoff_month=date(2026, 12, 1))
        nov = next(item for item in anual["monthlyBreakdown"] if item["referenceMonth"] == "2026-11-01")
        self.assertEqual(nov["macroVolumeM3"], 5000.0)
        self.assertEqual(nov["microVolumeM3"], 3000.0)
        self.assertIn("MACRO_OUTLIER_DETECTED", nov["quality"]["warnings"])
        self.assertIn("MICRO_OUTLIER_DETECTED", nov["quality"]["warnings"])

    def test_f01_modified_zscore_mad_zero_e_protecao_regime(self):
        # Série com MAD == 0 (3 valores iguais a 100) + pico extremo
        df_mad0 = pd.DataFrame({"Consumo": [100.0, 100.0, 100.0, 102.0, 900.0]})
        treated_mad0, mask_mad0 = tratar_outliers_modified_zscore(df_mad0, coluna="Consumo", limiar=3.5)
        self.assertTrue(bool(mask_mad0.loc[4]))
        self.assertFalse(bool(mask_mad0.loc[3]))  # pequeno ruído relativo (<25%) preservado
        self.assertEqual(treated_mad0.loc[4, "Consumo"], 100.0)

        # Proteção de mudança de regime (>= 50% outliers) não altera nada
        df_regime = pd.DataFrame({"Consumo": [100.0, 100.0, 100.0, 500.0, 500.0, 500.0]})
        treated_reg, mask_reg = tratar_outliers_modified_zscore(df_regime, coluna="Consumo", limiar=3.5)
        self.assertFalse(mask_reg.any())
        self.assertEqual(treated_reg["Consumo"].tolist(), df_regime["Consumo"].tolist())

    def test_f01_outlier_em_macro_global_nao_contamina_mm3(self):
        global_macro = pd.DataFrame([
            {"reference_month": "2026-07-01", "macro_m3": 2000.0},
            {"reference_month": "2026-08-01", "macro_m3": 2010.0},
            {"reference_month": "2026-09-01", "macro_m3": 1990.0},
            {"reference_month": "2026-10-01", "macro_m3": 2005.0},
            {"reference_month": "2026-11-01", "macro_m3": 9500.0},  # outlier
        ])
        eta_map = {
            "s1": pd.DataFrame([
                {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 1000.0},
                {"reference_month": "2026-10-01", "macro_m3": None, "micro_m3": 1000.0},
                {"reference_month": "2026-11-01", "macro_m3": None, "micro_m3": 1000.0},
            ])
        }
        mensal = projetar_ipd_mensal_global(eta_map, global_macro, date(2026, 12, 1))
        # [1990, 2005, 2002.5(mediana de 1990,2000,2005,2010)] -> média 1999.17
        self.assertAlmostEqual(mensal["macroVolumeM3"], 1999.17, places=2)
        self.assertIn("OUTLIER_ADJUSTED_HISTORY_USED", mensal["quality"]["warnings"])

    def test_f04_micro_zero_tratado_como_invalido_igual_macro(self):
        df = pd.DataFrame([
            {"reference_month": "2026-08-01", "macro_m3": 1000.0, "micro_m3": 600.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-09-01", "macro_m3": 1000.0, "micro_m3": 0.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-10-01", "macro_m3": 1000.0, "micro_m3": 700.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
        ])
        res = projetar_ipd_mensal_eta(df, "2AyVAYXTf69", "Santa Tereza", date(2026, 11, 1))
        # micro_m3=0.0 em 2026-09 deve ser excluído: média de [600.0, 700.0] = 650.0
        self.assertEqual(res["microVolumeM3"], 650.0)
        self.assertEqual(res["quality"]["historyMonthsUsed"], 2)

    def test_f05_global_isola_eta_atrasada_e_eta_valida_horizonte_por_serie(self):
        global_macro = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 5000.0},
            {"reference_month": "2026-10-01", "macro_m3": 5000.0},
            {"reference_month": "2026-11-01", "macro_m3": 5000.0},
        ])
        eta_map = {
            "s_ok": pd.DataFrame([
                {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 1500.0},
                {"reference_month": "2026-10-01", "macro_m3": None, "micro_m3": 1500.0},
                {"reference_month": "2026-11-01", "macro_m3": None, "micro_m3": 1500.0},
            ]),
            "s_stale": pd.DataFrame([
                {"reference_month": "2026-05-01", "macro_m3": None, "micro_m3": 800.0},
                {"reference_month": "2026-06-01", "macro_m3": None, "micro_m3": 800.0},
            ]),
        }
        mensal = projetar_ipd_mensal_global(eta_map, global_macro, date(2026, 12, 1))
        self.assertEqual(mensal["representedEtasCount"], 1)
        self.assertEqual(mensal["excludedEtasCount"], 1)
        self.assertEqual(mensal["microVolumeM3"], 1500.0)
        self.assertIn("STALE_ETAS_EXCLUDED_1", mensal["quality"]["warnings"])

        # Se TODAS as ETAs estiverem atrasadas > 3 meses, lança HorizonExceededError
        with self.assertRaises(HorizonExceededError):
            projetar_ipd_mensal_global({"s_stale": eta_map["s_stale"]}, global_macro, date(2026, 12, 1))

        # No anual global, s_stale não derruba o painel e só contribui dentro do limite de 3 meses
        anual = projetar_ipd_anual_global(eta_map, global_macro, 2026, cutoff_month=date(2026, 12, 1))
        dec = next(item for item in anual["monthlyBreakdown"] if item["referenceMonth"] == "2026-12-01")
        self.assertEqual(dec["representedEtasCount"], 1)
        self.assertEqual(dec["microVolumeM3"], 1500.0)

        # No mensal por ETA, se macro parar há 4 meses mesmo com micro recente, lança HorizonExceededError
        df_defasada = pd.DataFrame([
            {"reference_month": "2026-07-01", "macro_m3": 1000.0, "micro_m3": 600.0},
            {"reference_month": "2026-11-01", "macro_m3": None, "micro_m3": 650.0},
        ])
        with self.assertRaises(HorizonExceededError):
            projetar_ipd_mensal_eta(df_defasada, "2AyVAYXTf69", "Santa Tereza", date(2026, 12, 1))

    def test_f07_history_months_used_recursivo_e_precisao_sem_arredondamento_intermediario(self):
        df = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 1000.0, "micro_m3": 600.0},
            {"reference_month": "2026-10-01", "macro_m3": 1001.0, "micro_m3": 601.0},
            {"reference_month": "2026-11-01", "macro_m3": 1000.0, "micro_m3": 600.0},
        ])
        # h=2 (2027-01): janela [2026-10(obs), 2026-11(obs), 2026-12(proj)] -> 2 meses reais
        res_h2 = projetar_ipd_mensal_eta(df, "2AyVAYXTf69", "Santa Tereza", date(2027, 1, 1))
        self.assertEqual(res_h2["quality"]["historyMonthsUsed"], 2)
        self.assertEqual(res_h2["quality"]["projectedMonthsInWindow"], 1)
        self.assertIn("RECURSIVE_PROJECTION_USED", res_h2["quality"]["warnings"])
        self.assertIn("LOW_HISTORY_CONFIDENCE", res_h2["quality"]["warnings"])

        # h=3 (2027-02): janela [2026-11(obs), 2026-12(proj), 2027-01(proj)] -> 1 mês real
        res_h3 = projetar_ipd_mensal_eta(df, "2AyVAYXTf69", "Santa Tereza", date(2027, 2, 1))
        self.assertEqual(res_h3["quality"]["historyMonthsUsed"], 1)
        self.assertEqual(res_h3["quality"]["projectedMonthsInWindow"], 2)

        # Verifica precisão anual (1000.333... em 2026-12 sem arredondar antes da soma) e ausência de _raw_*
        anual = projetar_ipd_anual_eta(df, "2AyVAYXTf69", "Santa Tereza", 2026, cutoff_month=date(2026, 12, 1))
        self.assertEqual(anual["macroTotalM3"], 4001.33)
        for item in anual["monthlyBreakdown"]:
            self.assertFalse(any(k.startswith("_") for k in item.keys()))
        self.assertFalse(any(k.startswith("_") for k in res_h2.keys()))

    def test_validar_periodo_ipd_regras_de_borda(self):
        with self.assertRaises(ValueError):
            validar_periodo_ipd(date(2026, 10, 10), date(2026, 10, 1))
        with self.assertRaises(ValueError):
            validar_periodo_ipd(date(2026, 10, 1), date(2026, 10, 29))
        with self.assertRaises(ValueError):
            validar_periodo_ipd(date(2026, 2, 1), date(2026, 2, 28))
        with self.assertRaises(ValueError):
            validar_periodo_ipd(date(2026, 1, 1), date(2027, 1, 1))
        with self.assertRaises(ValueError):
            validar_periodo_ipd(date(2026, 3, 15), date(2027, 3, 14))

        _, _, sm30, em30, months30 = validar_periodo_ipd(date(2026, 10, 1), date(2026, 10, 30))
        self.assertEqual(sm30, pd.Timestamp("2026-10-01"))
        self.assertEqual(em30, pd.Timestamp("2026-10-01"))
        self.assertEqual(len(months30), 1)

        _, _, sm12, em12, months12 = validar_periodo_ipd(date(2026, 1, 1), date(2026, 12, 31))
        self.assertEqual(sm12, pd.Timestamp("2026-01-01"))
        self.assertEqual(em12, pd.Timestamp("2026-12-01"))
        self.assertEqual(len(months12), 12)

        _, _, sm_leap, em_leap, months_leap = validar_periodo_ipd(date(2024, 1, 1), date(2024, 12, 31))
        self.assertEqual(sm_leap, pd.Timestamp("2024-01-01"))
        self.assertEqual(em_leap, pd.Timestamp("2024-12-01"))
        self.assertEqual(len(months_leap), 12)

    def test_periodo_eta_misto_cruzando_ano_realizado_datas_quebradas_e_erros(self):
        df = pd.DataFrame([
            {"reference_month": "2026-08-01", "macro_m3": 9000.0, "micro_m3": 5400.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-09-01", "macro_m3": 10000.0, "micro_m3": 6000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-10-01", "macro_m3": 11000.0, "micro_m3": 6500.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-11-01", "macro_m3": 12000.0, "micro_m3": 7000.0, "macro_source": "OPERATIONAL_DB", "micro_source": "OPERATIONAL_DB"},
            {"reference_month": "2026-12-01", "macro_m3": 1500.0, "micro_m3": None, "macro_source": "OPERATIONAL_DB", "micro_source": "MISSING"},
        ])
        res_misto = projetar_ipd_periodo_eta(
            df,
            "2AyVAYXTf69",
            "Santa Tereza",
            date(2026, 9, 1),
            date(2027, 2, 28),
            cutoff_month=date(2026, 12, 1),
        )
        self.assertEqual(res_misto["referencePeriod"]["effectiveStartMonth"], "2026-09-01")
        self.assertEqual(res_misto["referencePeriod"]["effectiveEndMonth"], "2027-02-01")
        self.assertEqual(res_misto["referencePeriod"]["totalCycleMonths"], 6)
        self.assertEqual(res_misto["dataType"], "MIXED")
        self.assertEqual(res_misto["indicatorNature"], "MANAGEMENT_ESTIMATE")
        self.assertEqual(res_misto["operationalPeriod"]["realizedMonths"], 3)
        self.assertEqual(res_misto["operationalPeriod"]["projectedMonths"], 3)
        self.assertEqual(res_misto["operationalPeriod"]["missingMonths"], 0)
        self.assertNotIn("DATES_NORMALIZED_TO_CLOSED_MONTHS", res_misto["quality"]["warnings"])

        res_realizado = projetar_ipd_periodo_eta(
            df,
            "2AyVAYXTf69",
            "Santa Tereza",
            date(2026, 9, 15),
            date(2026, 11, 20),
            cutoff_month=date(2026, 12, 1),
        )
        self.assertEqual(res_realizado["dataType"], "REALIZED")
        self.assertEqual(res_realizado["indicatorNature"], "REALIZED_CONSOLIDATION")
        self.assertEqual(res_realizado["operationalPeriod"]["realizedMonths"], 3)
        self.assertEqual(res_realizado["operationalPeriod"]["projectedMonths"], 0)
        self.assertIn("DATES_NORMALIZED_TO_CLOSED_MONTHS", res_realizado["quality"]["warnings"])

        res_parcial = projetar_ipd_periodo_eta(
            df,
            "2AyVAYXTf69",
            "Santa Tereza",
            date(2026, 7, 1),
            date(2026, 11, 30),
            cutoff_month=date(2026, 12, 1),
        )
        self.assertEqual(res_parcial["operationalPeriod"]["missingMonths"], 1)
        self.assertIn("PARTIAL_PERIOD_CYCLE_4_OF_5_MONTHS", res_parcial["quality"]["warnings"])

        with self.assertRaises(HorizonExceededError):
            projetar_ipd_periodo_eta(
                df,
                "2AyVAYXTf69",
                "Santa Tereza",
                date(2026, 9, 1),
                date(2027, 3, 31),
                cutoff_month=date(2026, 12, 1),
            )

        with self.assertRaises(ValueError):
            projetar_ipd_periodo_eta(
                df,
                "2AyVAYXTf69",
                "Santa Tereza",
                date(2026, 1, 1),
                date(2026, 3, 31),
                cutoff_month=date(2026, 12, 1),
            )

    def test_periodo_global_misto_realizado_datas_quebradas_e_erros(self):
        global_macro = pd.DataFrame([
            {"reference_month": "2026-09-01", "macro_m3": 20000.0},
            {"reference_month": "2026-10-01", "macro_m3": 21000.0},
            {"reference_month": "2026-11-01", "macro_m3": 22000.0},
            {"reference_month": "2026-12-01", "macro_m3": 3000.0},
        ])
        eta_map = {
            "s1": pd.DataFrame([
                {"reference_month": "2026-09-01", "macro_m3": None, "micro_m3": 6000.0},
                {"reference_month": "2026-10-01", "macro_m3": None, "micro_m3": 6500.0},
                {"reference_month": "2026-11-01", "macro_m3": None, "micro_m3": 7000.0},
                {"reference_month": "2026-12-01", "macro_m3": None, "micro_m3": 500.0},
            ]),
        }
        res_misto = projetar_ipd_periodo_global(
            eta_map,
            global_macro,
            date(2026, 9, 10),
            date(2027, 2, 15),
            cutoff_month=date(2026, 12, 1),
        )
        self.assertEqual(res_misto["referencePeriod"]["effectiveStartMonth"], "2026-09-01")
        self.assertEqual(res_misto["referencePeriod"]["effectiveEndMonth"], "2027-02-01")
        self.assertEqual(res_misto["dataType"], "MIXED")
        self.assertEqual(res_misto["indicatorNature"], "MANAGEMENT_ESTIMATE")
        self.assertEqual(res_misto["operationalPeriod"]["realizedMonths"], 3)
        self.assertEqual(res_misto["operationalPeriod"]["projectedMonths"], 3)
        self.assertIn("DATES_NORMALIZED_TO_CLOSED_MONTHS", res_misto["quality"]["warnings"])
        self.assertGreater(res_misto["volumeBreakdown"]["realizedMacroVolumeM3"], 0)
        self.assertGreater(res_misto["volumeBreakdown"]["projectedMacroVolumeM3"], 0)

        res_realizado = projetar_ipd_periodo_global(
            eta_map,
            global_macro,
            date(2026, 9, 1),
            date(2026, 11, 30),
            cutoff_month=date(2026, 12, 1),
        )
        self.assertEqual(res_realizado["dataType"], "REALIZED")
        self.assertEqual(res_realizado["indicatorNature"], "REALIZED_CONSOLIDATION")
        self.assertEqual(res_realizado["operationalPeriod"]["projectedMonths"], 0)

        with self.assertRaises(HorizonExceededError):
            projetar_ipd_periodo_global(
                eta_map,
                global_macro,
                date(2026, 9, 1),
                date(2027, 3, 31),
                cutoff_month=date(2026, 12, 1),
            )

        with self.assertRaises(ValueError):
            projetar_ipd_periodo_global(
                eta_map,
                global_macro,
                date(2026, 1, 1),
                date(2026, 3, 31),
                cutoff_month=date(2026, 12, 1),
            )


class IpdInfrastructureTests(SimpleTestCase):
    def test_precedencia_banco_sobre_planilha_e_filtra_micro_zero(self):
        db_macro = pd.DataFrame([{"reference_month": pd.Timestamp("2026-08-01"), "macro_m3": 1100.0}])
        db_micro = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-07-01"), "micro_m3": 0.0},
            {"reference_month": pd.Timestamp("2026-08-01"), "micro_m3": 700.0},
        ])
        hist = pd.DataFrame([
            {"sensor_id": "2AyVAYXTf69", "reference_month": pd.Timestamp("2026-07-01"), "macro_tratada": 1000.0, "data_origin": "HISTORICAL_COMPLEMENT"},
            {"sensor_id": "2AyVAYXTf69", "reference_month": pd.Timestamp("2026-08-01"), "macro_tratada": 900.0, "data_origin": "HISTORICAL_IMPUTED"},
        ])
        merged = mesclar_serie_eta(db_macro, db_micro, hist, "2AyVAYXTf69")
        jul = merged.loc[merged["reference_month"] == pd.Timestamp("2026-07-01")].iloc[0]
        aug = merged.loc[merged["reference_month"] == pd.Timestamp("2026-08-01")].iloc[0]
        self.assertTrue(pd.isna(jul["micro_m3"]))
        self.assertEqual(jul["micro_source"], "MISSING")
        self.assertEqual(aug["macro_m3"], 1100.0)
        self.assertEqual(aug["macro_source"], "OPERATIONAL_DB")

    def test_repositorio_macro_sensor_converte_utc_e_filtra_mes_exclusivo(self):
        cache.clear()
        repo = IpdRepository(engine=MagicMock())
        # 20 dias prévios em nov/2026 + 2026-12-01T01:00:00Z (30/11 22h em Fortaleza) = 21/30 dias (70%)
        # 2026-12-01T04:00:00Z = 2026-12-01T01:00:00-03:00 (dezembro em Fortaleza, deve ser excluído)
        rows = [
            {"Data": pd.Timestamp(f"2026-11-{day:02d} 12:00:00"), "Valor": 20.0}
            for day in range(1, 21)
        ]
        rows.extend([
            {"Data": pd.Timestamp("2026-12-01 01:00:00"), "Valor": 100.0},
            {"Data": pd.Timestamp("2026-12-01 04:00:00"), "Valor": 999.0},
        ])
        sql_df = pd.DataFrame(rows)
        with patch.object(repo, "_read_sql", return_value=sql_df) as mock_sql:
            res = repo.buscar_macro_mensal_sensor(
                "2AyVAYXTf69",
                pd.Timestamp("2026-11-01"),
                pd.Timestamp("2026-12-01"),
            )
        _, params = mock_sql.call_args[0]
        self.assertEqual(params["inicio"], pd.Timestamp("2026-11-01 03:00:00").to_pydatetime())
        self.assertEqual(params["fim"], pd.Timestamp("2026-12-01 03:00:00").to_pydatetime())
        self.assertEqual(len(res), 1)
        self.assertEqual(res.loc[0, "reference_month"], pd.Timestamp("2026-11-01"))
        self.assertEqual(res.loc[0, "macro_m3"], 500.0)

    def test_f02_repositorio_descarta_mes_com_cobertura_inferior_a_70_porcento(self):
        cache.clear()
        repo = IpdRepository(engine=MagicMock())
        # Novembro com apenas 20/30 dias (66.7% < 70%) -> descartado
        # Outubro com 22/31 dias (71.0% >= 70%) e duplicata exata -> mantido deduplicado
        rows = [
            {"Data": pd.Timestamp(f"2026-10-{day:02d} 12:00:00"), "Valor": 10.0}
            for day in range(1, 23)
        ]
        rows.append({"Data": pd.Timestamp("2026-10-01 12:00:00"), "Valor": 10.0})  # duplicata exata
        rows.extend([
            {"Data": pd.Timestamp(f"2026-11-{day:02d} 12:00:00"), "Valor": 50.0}
            for day in range(1, 21)
        ])
        with patch.object(repo, "_read_sql", return_value=pd.DataFrame(rows)):
            res = repo.buscar_macro_mensal_sensor(
                "2AyVAYXTf69",
                pd.Timestamp("2026-10-01"),
                pd.Timestamp("2026-12-01"),
            )
        self.assertEqual(len(res), 1)
        self.assertEqual(res.loc[0, "reference_month"], pd.Timestamp("2026-10-01"))
        self.assertEqual(res.loc[0, "macro_m3"], 220.0)

    def test_f03_repositorio_global_nao_desloca_dia_primeiro_para_mes_anterior_e_valida_cobertura(self):
        cache.clear()
        repo = IpdRepository(engine=MagicMock())
        # 21 dias em nov/2026 começando em 2026-11-01 00:00:00 (não deve cair em outubro!)
        rows_nov = [
            {"Data": pd.Timestamp(f"2026-11-{day:02d} 00:00:00"), "Valor": 100.0}
            for day in range(1, 22)
        ]
        # Dezembro com apenas 5 dias (16.1% < 70%) -> descartado
        rows_dec = [
            {"Data": pd.Timestamp(f"2026-12-{day:02d} 00:00:00"), "Valor": 100.0}
            for day in range(1, 6)
        ]
        with patch.object(repo, "_read_sql", return_value=pd.DataFrame(rows_nov + rows_dec)):
            res = repo.buscar_macro_mensal_global(
                1,
                pd.Timestamp("2026-11-01"),
                pd.Timestamp("2027-01-01"),
            )
        self.assertEqual(len(res), 1)
        self.assertEqual(res.loc[0, "reference_month"], pd.Timestamp("2026-11-01"))
        self.assertEqual(res.loc[0, "macro_m3"], 2100.0)

        # Se todos os meses tiverem cobertura < 70%, deve lançar DataNotFoundError
        cache.clear()
        with patch.object(repo, "_read_sql", return_value=pd.DataFrame(rows_dec)):
            with self.assertRaises(DataNotFoundError):
                repo.buscar_macro_mensal_global(1, pd.Timestamp("2026-12-01"), pd.Timestamp("2027-01-01"))

    def test_f04_repositorio_micro_descarta_volume_zero(self):
        cache.clear()
        repo = IpdRepository(engine=MagicMock())
        sql_sensor = pd.DataFrame([
            {"id": 1, "deviceId": "dev1", "periodStart": "2026-10-01", "volumeM3": 0.0, "updatedAt": "2026-10-02"},
            {"id": 2, "deviceId": "dev1", "periodStart": "2026-11-01", "volumeM3": 500.0, "updatedAt": "2026-11-02"},
        ])
        with patch.object(repo, "_read_sql", return_value=sql_sensor):
            res_s = repo.buscar_micro_mensal_sensor("s1", pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-01"))
        self.assertEqual(len(res_s), 1)
        self.assertEqual(res_s.loc[0, "reference_month"], pd.Timestamp("2026-11-01"))

        sql_unit = pd.DataFrame([
            {"sensor_id": "s1", "deviceId": "dev1", "periodStart": "2026-10-01", "volumeM3": 0.0, "updatedAt": "2026-10-02", "id": 1},
            {"sensor_id": "s1", "deviceId": "dev1", "periodStart": "2026-11-01", "volumeM3": 500.0, "updatedAt": "2026-11-02", "id": 2},
        ])
        with patch.object(repo, "_read_sql", return_value=sql_unit):
            res_u = repo.buscar_micro_mensal_unidade(1, pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-01"))
        self.assertEqual(len(res_u), 1)
        self.assertEqual(res_u.loc[0, "reference_month"], pd.Timestamp("2026-11-01"))


class IpdUseCaseTests(SimpleTestCase):
    def setUp(self):
        self.repo = MagicMock()
        self.repo.buscar_metadados_sensor.return_value = {"nome": "Santa Tereza"}
        self.uc = IpdUseCase(ipd_repo=self.repo, current_month_provider=lambda: pd.Timestamp("2026-12-01"))

    def test_mensal_eta_corta_janelas_em_mes_anterior_e_filtra_planilha(self):
        self.repo.buscar_macro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 10000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 11000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 12000.0},
        ])
        self.repo.buscar_micro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        hist_excel = pd.DataFrame([
            {"sensor_id": "2AyVAYXTf69", "reference_month": pd.Timestamp("2026-08-01"), "macro_tratada": 9000.0, "data_origin": "HISTORICAL_COMPLEMENT"},
            {"sensor_id": "2AyVAYXTf69", "reference_month": pd.Timestamp("2026-12-01"), "macro_tratada": 99999.0, "data_origin": "HISTORICAL_COMPLEMENT"},
        ])

        with patch("appSM.application.ipd_use_case.carregar_historico_planilha_saneado", return_value=hist_excel):
            res_current = self.uc.mensal_eta("2AyVAYXTf69", date(2026, 12, 8))
            _, inicio_cur, fim_cur = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_cur, pd.Timestamp("2026-12-01"))
            self.assertEqual(inicio_cur, pd.Timestamp("2024-12-01"))
            self.assertEqual(res_current["dataType"], "PROJECTED")
            self.assertEqual(res_current["macroSource"], "PROJECTED_MM3")
            self.assertEqual(res_current["microSource"], "PROJECTED_MM3")

            self.uc.mensal_eta("2AyVAYXTf69", date(2027, 1, 10))
            _, _, fim_future = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_future, pd.Timestamp("2026-12-01"))

            self.uc.mensal_eta("2AyVAYXTf69", date(2026, 10, 15))
            _, _, fim_past = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_past, pd.Timestamp("2026-10-01"))

    def test_mensal_global_usa_cutoff_anterior_ao_mes_corrente(self):
        self.repo.buscar_macro_mensal_global.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 20000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 21000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 22000.0},
        ])
        self.repo.buscar_sensores_unidade.return_value = [{"id": "s1"}]
        self.repo.buscar_micro_mensal_unidade.return_value = pd.DataFrame([
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])

        res = self.uc.mensal_global(1, date(2026, 12, 8))
        _, inicio_g, fim_g = self.repo.buscar_macro_mensal_global.call_args[0]
        self.assertEqual(inicio_g, pd.Timestamp("2024-12-01"))
        self.assertEqual(fim_g, pd.Timestamp("2026-12-01"))
        self.assertEqual(res["dataType"], "PROJECTED")
        self.assertEqual(res["macroSource"], "PROJECTED_MM3")

    def test_anual_eta_e_global_aplicam_cutoff_no_ano_corrente_e_fecham_ano_passado(self):
        self.repo.buscar_macro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 10000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 11000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 12000.0},
        ])
        self.repo.buscar_micro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        with patch("appSM.application.ipd_use_case.carregar_historico_planilha_saneado", return_value=pd.DataFrame()):
            res_2026 = self.uc.anual_eta("2AyVAYXTf69", 2026)
            _, _, fim_2026 = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_2026, pd.Timestamp("2026-12-01"))
            self.assertEqual(res_2026["operationalPeriod"]["projectedMonths"], 1)

        self.repo.buscar_macro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2025-11-01"), "macro_m3": 10000.0},
            {"reference_month": pd.Timestamp("2025-12-01"), "macro_m3": 11000.0},
        ])
        self.repo.buscar_micro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2025-11-01"), "micro_m3": 6000.0},
            {"reference_month": pd.Timestamp("2025-12-01"), "micro_m3": 6500.0},
        ])
        with patch("appSM.application.ipd_use_case.carregar_historico_planilha_saneado", return_value=pd.DataFrame()):
            self.uc.anual_eta("2AyVAYXTf69", 2025)
            _, _, fim_2025 = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_2025, pd.Timestamp("2026-01-01"))

        self.repo.buscar_macro_mensal_global.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 20000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 21000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 22000.0},
        ])
        self.repo.buscar_sensores_unidade.return_value = [{"id": "s1"}]
        self.repo.buscar_micro_mensal_unidade.return_value = pd.DataFrame([
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        res_global_2026 = self.uc.anual_global(1, 2026)
        _, _, fim_global_2026 = self.repo.buscar_macro_mensal_global.call_args[0]
        self.assertEqual(fim_global_2026, pd.Timestamp("2026-12-01"))
        self.assertEqual(res_global_2026["operationalPeriod"]["projectedMonths"], 1)

    def test_logs_dados_utilizados_e_projecao_mm3_em_todos_cenarios(self):
        self.repo.buscar_macro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 10000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 11000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 12000.0},
        ])
        self.repo.buscar_micro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        with patch("appSM.application.ipd_use_case.carregar_historico_planilha_saneado", return_value=pd.DataFrame()):
            with self.assertLogs("appSM.application.ipd_use_case", level="INFO") as cm_mensal:
                self.uc.mensal_eta("2AyVAYXTf69", date(2026, 12, 8))
            mensal_logs = "\n".join(cm_mensal.output)
            self.assertIn("[IPD_MM3] event=input_data scenario=mensal_eta", mensal_logs)
            self.assertIn("window=2024-12-01..2026-12-01", mensal_logs)
            self.assertIn('"macro_m3": 10000.0', mensal_logs)
            self.assertIn("[IPD_MM3] event=projection_generated scenario=mensal_eta", mensal_logs)
            self.assertIn('"macroVolumeM3": 11000.0', mensal_logs)

            with self.assertLogs("appSM.application.ipd_use_case", level="INFO") as cm_anual:
                self.uc.anual_eta("2AyVAYXTf69", 2026)
            anual_logs = "\n".join(cm_anual.output)
            self.assertIn("[IPD_MM3] event=input_data scenario=anual_eta", anual_logs)
            self.assertIn("series=", anual_logs)
            self.assertIn("[IPD_MM3] event=projection_generated scenario=anual_eta", anual_logs)
            self.assertIn('"ipdWeightedPercent":', anual_logs)

        self.repo.buscar_macro_mensal_global.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 20000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 21000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 22000.0},
        ])
        self.repo.buscar_sensores_unidade.return_value = [{"id": "s1"}]
        self.repo.buscar_micro_mensal_unidade.return_value = pd.DataFrame([
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        with self.assertLogs("appSM.application.ipd_use_case", level="INFO") as cm_global_m:
            self.uc.mensal_global(1, date(2026, 12, 8))
        global_m_logs = "\n".join(cm_global_m.output)
        self.assertIn("[IPD_MM3] event=input_data scenario=mensal_global", global_m_logs)
        self.assertIn("global_macro=", global_m_logs)
        self.assertIn("eta_micro=", global_m_logs)
        self.assertIn("[IPD_MM3] event=projection_generated scenario=mensal_global", global_m_logs)
        self.assertIn('"macroVolumeM3": 21000.0', global_m_logs)

        with self.assertLogs("appSM.application.ipd_use_case", level="INFO") as cm_global_a:
            self.uc.anual_global(1, 2026)
        global_a_logs = "\n".join(cm_global_a.output)
        self.assertIn("[IPD_MM3] event=input_data scenario=anual_global", global_a_logs)
        self.assertIn("global_macro=", global_a_logs)
        self.assertIn("eta_micro=", global_a_logs)
        self.assertIn("[IPD_MM3] event=projection_generated scenario=anual_global", global_a_logs)
        self.assertIn('"ipdWeightedPercent":', global_a_logs)

    def test_periodo_eta_e_global_janelas_logs_e_nao_encontrado(self):
        self.repo.buscar_macro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 10000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 11000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 12000.0},
        ])
        self.repo.buscar_micro_mensal_sensor.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        hist_excel = pd.DataFrame([
            {"sensor_id": "2AyVAYXTf69", "reference_month": pd.Timestamp("2026-08-01"), "macro_tratada": 9000.0, "data_origin": "HISTORICAL_COMPLEMENT"},
            {"sensor_id": "2AyVAYXTf69", "reference_month": pd.Timestamp("2026-12-01"), "macro_tratada": 99999.0, "data_origin": "HISTORICAL_COMPLEMENT"},
        ])
        with patch("appSM.application.ipd_use_case.carregar_historico_planilha_saneado", return_value=hist_excel):
            with self.assertLogs("appSM.application.ipd_use_case", level="INFO") as cm_eta:
                res_misto = self.uc.periodo_eta("2AyVAYXTf69", date(2026, 9, 1), date(2027, 1, 31))
            _, inicio_m, fim_m = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_m, pd.Timestamp("2026-12-01"))
            self.assertEqual(inicio_m, pd.Timestamp("2024-03-01"))
            self.assertEqual(res_misto["operationalPeriod"]["realizedMonths"], 3)
            self.assertEqual(res_misto["operationalPeriod"]["projectedMonths"], 2)
            eta_logs = "\n".join(cm_eta.output)
            self.assertIn("[IPD_MM3] event=input_data scenario=periodo_eta", eta_logs)
            self.assertIn("[IPD_MM3] event=projection_generated scenario=periodo_eta", eta_logs)

            self.uc.periodo_eta("2AyVAYXTf69", date(2026, 9, 1), date(2026, 10, 31))
            _, _, fim_passado = self.repo.buscar_macro_mensal_sensor.call_args[0]
            self.assertEqual(fim_passado, pd.Timestamp("2026-11-01"))

        self.repo.buscar_macro_mensal_sensor.return_value = pd.DataFrame(columns=["reference_month", "macro_m3"])
        self.repo.buscar_micro_mensal_sensor.return_value = pd.DataFrame(columns=["reference_month", "micro_m3"])
        with patch("appSM.application.ipd_use_case.carregar_historico_planilha_saneado", return_value=pd.DataFrame()):
            with self.assertRaises(ConsumoNaoEncontrado):
                self.uc.periodo_eta("2AyVAYXTf69", date(2026, 9, 1), date(2026, 11, 30))

        self.repo.buscar_macro_mensal_global.return_value = pd.DataFrame([
            {"reference_month": pd.Timestamp("2026-09-01"), "macro_m3": 20000.0},
            {"reference_month": pd.Timestamp("2026-10-01"), "macro_m3": 21000.0},
            {"reference_month": pd.Timestamp("2026-11-01"), "macro_m3": 22000.0},
        ])
        self.repo.buscar_sensores_unidade.return_value = [{"id": "s1"}]
        self.repo.buscar_micro_mensal_unidade.return_value = pd.DataFrame([
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-09-01"), "micro_m3": 6000.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-10-01"), "micro_m3": 6500.0},
            {"sensor_id": "s1", "reference_month": pd.Timestamp("2026-11-01"), "micro_m3": 7000.0},
        ])
        with self.assertLogs("appSM.application.ipd_use_case", level="INFO") as cm_glob:
            res_glob = self.uc.periodo_global(1, date(2026, 9, 1), date(2027, 1, 31))
        _, _, fim_g = self.repo.buscar_macro_mensal_global.call_args[0]
        self.assertEqual(fim_g, pd.Timestamp("2026-12-01"))
        self.assertEqual(res_glob["operationalPeriod"]["realizedMonths"], 3)
        self.assertEqual(res_glob["operationalPeriod"]["projectedMonths"], 2)
        glob_logs = "\n".join(cm_glob.output)
        self.assertIn("[IPD_MM3] event=input_data scenario=periodo_global", glob_logs)
        self.assertIn("[IPD_MM3] event=projection_generated scenario=periodo_global", glob_logs)

        self.repo.buscar_sensores_unidade.return_value = []
        self.repo.buscar_micro_mensal_unidade.return_value = pd.DataFrame(columns=["sensor_id", "reference_month", "micro_m3"])
        with self.assertRaises(ConsumoNaoEncontrado):
            self.uc.periodo_global(1, date(2026, 9, 1), date(2026, 11, 30))


class IpdApiTests(APITestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(username="ipd_tester", password="strong-password-123")
        self.client.force_authenticate(user=self.user)

    def test_v2_ipd_eta_monthly_sucesso(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.mensal_eta.return_value = {"etaId": "2AyVAYXTf69", "ipdPercent": 35.0}
            resp = self.client.post(
                reverse("ipd-eta-monthly"),
                {"sensor_id": "2AyVAYXTf69", "reference_month": "2026-10-01"},
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["ipdPercent"], 35.0)

    def test_v2_ipd_global_monthly_404_quando_nao_encontrado(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.mensal_global.side_effect = ConsumoNaoEncontrado("Sem dados")
            resp = self.client.post(
                reverse("ipd-global-monthly"),
                {"unidade_id": 1, "reference_month": "2026-10-01"},
                format="json",
            )
        self.assertEqual(resp.status_code, 404)

    def test_v2_ipd_anual_422_quando_horizonte_excedido(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.anual_global.side_effect = HorizonExceededError("Horizonte > 3 meses")
            resp = self.client.post(
                reverse("ipd-global-annual"),
                {"unidade_id": 1, "year": 2027},
                format="json",
            )
        self.assertEqual(resp.status_code, 422)

    def test_v2_ipd_eta_annual_sucesso(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.anual_eta.return_value = {"etaId": "2AyVAYXTf69", "ipdWeightedPercent": 40.5}
            resp = self.client.post(
                reverse("ipd-eta-annual"),
                {"sensor_id": "2AyVAYXTf69", "year": 2026},
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["ipdWeightedPercent"], 40.5)

    def test_v2_ipd_logs_sucesso_e_erro(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.mensal_eta.return_value = {"etaId": "2AyVAYXTf69", "ipdPercent": 35.0}
            with self.assertLogs("appSM.api.views", level="INFO") as cm_ok:
                resp = self.client.post(
                    reverse("ipd-eta-monthly"),
                    {"sensor_id": "2AyVAYXTf69", "reference_month": "2026-10-01"},
                    format="json",
                )
            self.assertEqual(resp.status_code, 200)
            ok_logs = "\n".join(cm_ok.output)
            self.assertIn("[IPD_API] event=request_received route=", ok_logs)
            self.assertIn("payload=", ok_logs)
            self.assertIn("[IPD_API] event=request_completed route=", ok_logs)
            self.assertIn("status=200", ok_logs)
            self.assertIn('mm3_projection={"etaId": "2AyVAYXTf69", "ipdPercent": 35.0}', ok_logs)

        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.mensal_global.side_effect = ConsumoNaoEncontrado("Sem dados")
            with self.assertLogs("appSM.api.views", level="WARNING") as cm_404:
                resp_404 = self.client.post(
                    reverse("ipd-global-monthly"),
                    {"unidade_id": 1, "reference_month": "2026-10-01"},
                    format="json",
                )
            self.assertEqual(resp_404.status_code, 404)
            self.assertIn("[IPD_API] event=request_failed", "\n".join(cm_404.output))
            self.assertIn("status=404", "\n".join(cm_404.output))

        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.anual_global.side_effect = HorizonExceededError("Horizonte > 3 meses")
            with self.assertLogs("appSM.api.views", level="WARNING") as cm_422:
                resp_422 = self.client.post(
                    reverse("ipd-global-annual"),
                    {"unidade_id": 1, "year": 2027},
                    format="json",
                )
            self.assertEqual(resp_422.status_code, 422)
            self.assertIn("[IPD_API] event=request_failed", "\n".join(cm_422.output))
            self.assertIn("status=422", "\n".join(cm_422.output))

    def test_v2_ipd_eta_period_sucesso_validacoes_e_erros(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.periodo_eta.return_value = {"etaId": "2AyVAYXTf69", "ipdWeightedPercent": 38.5}
            resp = self.client.post(
                reverse("ipd-eta-period"),
                {"sensor_id": "2AyVAYXTf69", "start_date": "2026-08-01", "end_date": "2026-11-30"},
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["ipdWeightedPercent"], 38.5)
        mock_uc_cls.return_value.periodo_eta.assert_called_once_with(
            sensor_id="2AyVAYXTf69",
            start_date=date(2026, 8, 1),
            end_date=date(2026, 11, 30),
        )

        # Validações de período (422)
        for start_str, end_str in [
            ("2026-10-01", "2026-10-29"),
            ("2026-01-01", "2027-01-01"),
            ("2026-11-10", "2026-10-01"),
        ]:
            resp_bad = self.client.post(
                reverse("ipd-eta-period"),
                {"sensor_id": "2AyVAYXTf69", "start_date": start_str, "end_date": end_str},
                format="json",
            )
            self.assertEqual(resp_bad.status_code, 422)

        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.periodo_eta.side_effect = HorizonExceededError("Horizonte > 3 meses")
            resp_h = self.client.post(
                reverse("ipd-eta-period"),
                {"sensor_id": "2AyVAYXTf69", "start_date": "2026-10-01", "end_date": "2027-03-31"},
                format="json",
            )
        self.assertEqual(resp_h.status_code, 422)

        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.periodo_eta.side_effect = ConsumoNaoEncontrado("Sem dados")
            resp_404 = self.client.post(
                reverse("ipd-eta-period"),
                {"sensor_id": "2AyVAYXTf69", "start_date": "2026-08-01", "end_date": "2026-11-30"},
                format="json",
            )
        self.assertEqual(resp_404.status_code, 404)

    def test_v2_ipd_global_period_sucesso_validacoes_e_erros(self):
        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.periodo_global.return_value = {"ipdWeightedPercent": 42.1}
            resp = self.client.post(
                reverse("ipd-global-period"),
                {"unidade_id": 1, "start_date": "2026-08-01", "end_date": "2026-11-30"},
                format="json",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["ipdWeightedPercent"], 42.1)
        mock_uc_cls.return_value.periodo_global.assert_called_once_with(
            unidade_id=1,
            start_date=date(2026, 8, 1),
            end_date=date(2026, 11, 30),
            recurso_id=1,
        )

        resp_bad = self.client.post(
            reverse("ipd-global-period"),
            {"unidade_id": 1, "start_date": "2026-03-15", "end_date": "2027-03-14"},
            format="json",
        )
        self.assertEqual(resp_bad.status_code, 422)

        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.periodo_global.side_effect = HorizonExceededError("Horizonte > 3 meses")
            resp_h = self.client.post(
                reverse("ipd-global-period"),
                {"unidade_id": 1, "start_date": "2026-10-01", "end_date": "2027-03-31"},
                format="json",
            )
        self.assertEqual(resp_h.status_code, 422)

        with patch("appSM.api.views.IpdUseCase") as mock_uc_cls:
            mock_uc_cls.return_value.periodo_global.side_effect = ConsumoNaoEncontrado("Sem dados")
            resp_404 = self.client.post(
                reverse("ipd-global-period"),
                {"unidade_id": 1, "start_date": "2026-08-01", "end_date": "2026-11-30"},
                format="json",
            )
        self.assertEqual(resp_404.status_code, 404)
