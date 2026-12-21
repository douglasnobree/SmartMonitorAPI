"""
Módulo de saneamento histórico e mapeamento transitório de macromedidores (IPD).

Reproduz as regras de saneamento da Fase 1 do estudo experimental, preservando
valores originais, valores tratados, regra aplicada, justificativa e classificação.
"""

from typing import Optional
import pandas as pd

# Mapeamento oficial validado: sensor_id (11 chars) -> metadados da ETA.
# Nota: Pitombeira (g8xyr3uEwvi) e Sítio Poró (zyKjFwTSPYG) permanecem fora do
# mapeamento automático da planilha até confirmação na tabela Sensor do MySQL.
ETA_SENSOR_MAPPING: dict[str, dict[str, str]] = {
    "2AyVAYXTf69": {"eta_name": "04 - SANTA TEREZA", "official_name": "Santa Tereza"},
    "euV6g1taotF": {"eta_name": "05 - LAGOA DOS PORCOS", "official_name": "Lagoa dos Porcos"},
    "XZPpv2go1xN": {"eta_name": "20 - MIGUEL PEREIRA", "official_name": "Miguel Pereira"},
    "f4si3aKuc6k": {"eta_name": "26 - RAMAL DE FLORES", "official_name": "Ramal de Flores"},
    "QChv7ceeBS5": {"eta_name": "46 - LAGOA DOS CAVALOS", "official_name": "Lagoa dos Cavalos"},
    "H6HYSrFC9YF": {"eta_name": "53 - SERRA CAIADA", "official_name": "Serra Caiada"},
    "EvCw9mAnCS7": {"eta_name": "66 - NOVO CASTANHÃO", "official_name": "Novo Castanhão"},
    "rtA8CCHXaNh": {"eta_name": "76 - SARGENTO", "official_name": "Sargento"},
    "LaBS5L476z7": {"eta_name": "79 - VARZEA ALEGRE IRACEMA", "official_name": "Várzea Alegre"},
    "3JDpeVUHCFE": {"eta_name": "91 - SITIO BANDEIRA", "official_name": "Sítio Bandeira"},
    "yBvAT2VtgGx": {"eta_name": "92 - LAGOA DAS PEDRAS", "official_name": "Pedras"},
}

PLANILHA_TO_SENSOR_ID: dict[str, str] = {
    meta["eta_name"].strip().upper(): sensor_id
    for sensor_id, meta in ETA_SENSOR_MAPPING.items()
}

UNMAPPED_OFFICIAL_SENSORS: dict[str, str] = {
    "g8xyr3uEwvi": "Pitombeira (pendente vínculo entre 98 - PITOMBEIRA I e 99 - PITOMBEIRA II)",
    "zyKjFwTSPYG": "Sítio Poró (pendente identificação frente às 13 ETAs do estudo)",
}


def resolve_sensor_id_from_planilha(macromedidor_nome: str) -> Optional[str]:
    """Resolve o sensor_id a partir do nome da ETA na planilha histórica."""
    if not isinstance(macromedidor_nome, str):
        return None
    return PLANILHA_TO_SENSOR_ID.get(macromedidor_nome.strip().upper())


def sanear_historico_macromedicao(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica saneamento rastreável aos registros históricos complementares de macromedição.

    Espera colunas mínimas: `sensor_id`, `reference_month`, `macro_original` e
    opcionalmente `status_planilha` / `ocorrencia`.
    Preserva `macro_original`, `macro_tratada`, `regra_aplicada`, `justificativa`,
    `status_macro` e `data_origin`. Registros `IMPUTADO_HISTORICO` são mantidos
    em `macro_tratada` para compor a janela da MM3 conforme decisão do projeto.
    """
    if df_raw.empty:
        return pd.DataFrame(
            columns=[
                "sensor_id",
                "reference_month",
                "macro_original",
                "macro_tratada",
                "regra_aplicada",
                "justificativa",
                "status_macro",
                "data_origin",
            ]
        )

    df = df_raw.copy()
    df["reference_month"] = pd.to_datetime(df["reference_month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    df["macro_original"] = pd.to_numeric(df["macro_original"], errors="coerce")
    df = df.dropna(subset=["sensor_id", "reference_month"]).copy()

    tratados = []
    regra_list = []
    justificativa_list = []
    status_list = []
    origin_list = []

    for _, row in df.iterrows():
        val = row["macro_original"]
        status_src = str(row.get("status_planilha", "") or "").strip().upper()
        ocorrencia = str(row.get("ocorrencia", "") or "").strip()

        if status_src == "IMPUTADO_HISTORICO" or ocorrencia == "905":
            if pd.notna(val) and val > 0:
                tratados.append(float(val))
                regra_list.append("PRESERVAR_IMPUTADO_HISTORICO_905")
                justificativa_list.append("Reconstrução histórica pós-ocorrência 905 mantida na janela MM3.")
                status_list.append("IMPUTADO_HISTORICO")
                origin_list.append("HISTORICAL_IMPUTED")
            else:
                tratados.append(None)
                regra_list.append("INVALIDAR_IMPUTADO_NULO_OU_NAO_POSITIVO")
                justificativa_list.append("Registro imputado sem volume positivo válido.")
                status_list.append("INVALIDO_NEGATIVO_OU_ZERO")
                origin_list.append("HISTORICAL_IMPUTED")
        elif pd.isna(val) or val <= 0:
            tratados.append(None)
            regra_list.append("INVALIDAR_MACRO_NAO_POSITIVA")
            justificativa_list.append("Macromedição nula, zero ou negativa invalidada (nunca tratada como 0).")
            status_list.append("INVALIDO_NEGATIVO_OU_ZERO")
            origin_list.append("HISTORICAL_COMPLEMENT")
        else:
            tratados.append(float(val))
            regra_list.append("MANTER_HISTORICO_VALIDO")
            justificativa_list.append("Registro histórico complementar válido.")
            status_list.append("VALIDO")
            origin_list.append("HISTORICAL_COMPLEMENT")

    df["macro_tratada"] = tratados
    df["regra_aplicada"] = regra_list
    df["justificativa"] = justificativa_list
    df["status_macro"] = status_list
    df["data_origin"] = origin_list
    return df.sort_values(["sensor_id", "reference_month"]).reset_index(drop=True)


def excesso_pico_diario(volumes: pd.Series) -> float:
    """Estima o excesso de um possível acumulado de instalação no ciclo.

    Exige sete outros dias positivos e compara também com o segundo maior
    volume para preservar aumentos sustentados.
    """
    positivos = volumes[volumes > 0].sort_values(ascending=False)
    if len(positivos) < 8:
        return 0.0
    pico = positivos.iloc[0]
    mediana = positivos.iloc[1:].median()
    if pico > 5 * mediana and pico > 3 * positivos.iloc[1]:
        return float(pico - mediana)
    return 0.0
