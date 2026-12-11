from typing import Literal
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def tratar_outliers_iqr(
    df: pd.DataFrame,
    coluna: str = "Consumo",
    multiplicador: float = 1.5,
    substituicao: Literal["media", "mediana"] = "mediana",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Detecta outliers pelo método IQR e substitui pelo valor de referência.

    Args:
        multiplicador: 1.5 para classificação (mais sensível), 3.0 para predição (mais conservador)
        substituicao: "media" para classificação estatística, "mediana" para predição
    """
    if df.empty or coluna not in df.columns:
        return df, pd.Series([False] * len(df), index=df.index)

    df_pos = df[df[coluna] > 0]
    # Se não houver ao menos 4 leituras positivas, não há base estatística suficiente para IQR
    if len(df_pos) < 4:
        return df, pd.Series([False] * len(df), index=df.index)

    q1 = df_pos[coluna].quantile(0.25)
    q3 = df_pos[coluna].quantile(0.75)
    iqr = q3 - q1

    if pd.isna(iqr) or iqr == 0:
        return df, pd.Series([False] * len(df), index=df.index)

    limite_inferior = q1 - multiplicador * iqr
    limite_superior = q3 + multiplicador * iqr

    mascara_outliers = (df[coluna] > 0) & (
        (df[coluna] < limite_inferior) |
        (df[coluna] > limite_superior)
    )

    total_outliers = int(mascara_outliers.sum())
    if total_outliers == 0:
        return df, mascara_outliers

    # Proteção: se 50% ou mais dos dados positivos forem marcados como outliers, é variação de regime e não ruído
    if total_outliers >= len(df_pos) * 0.5:
        return df, pd.Series([False] * len(df), index=df.index)

    mascara_validos = (df[coluna] > 0) & (~mascara_outliers)
    if substituicao == "media":
        valor_referencia = df.loc[mascara_validos, coluna].mean()
        if pd.isna(valor_referencia):
            valor_referencia = df_pos[coluna].mean()
    else: # mediana
        valor_referencia = df.loc[mascara_validos, coluna].median()
        if pd.isna(valor_referencia):
            valor_referencia = df_pos[coluna].median()

    df.loc[mascara_outliers, coluna] = valor_referencia

    logger.info(
        f"Outliers tratados: {total_outliers} valores substituídos "
        f"pela {substituicao} {valor_referencia:.4f}"
    )

    return df, mascara_outliers


def tratar_outliers_modified_zscore(
    df: pd.DataFrame,
    coluna: str = "Consumo",
    limiar: float = 3.5,
    min_rel_diff_quando_mad_zero: float = 0.25,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Detecta outliers pelo método Modified Z-Score (baseado em Mediana e MAD)
    e substitui pela mediana dos valores positivos não-outliers, sem mutar o DataFrame original.

    Args:
        df: DataFrame de entrada.
        coluna: Nome da coluna numérica a ser analisada.
        limiar: Limiar padrão de Iglewicz & Hoaglin (3.5).
        min_rel_diff_quando_mad_zero: Diferença relativa mínima à mediana quando MAD == 0
            para evitar falsos positivos em séries com >=50% de valores repetidos.
    """
    df_result = df.copy()
    false_mask = pd.Series([False] * len(df_result), index=df_result.index)
    if df_result.empty or coluna not in df_result.columns:
        return df_result, false_mask

    valores_num = pd.to_numeric(df_result[coluna], errors="coerce")
    valid_pos_mask = valores_num.notna() & (valores_num > 0)
    s_pos = valores_num.loc[valid_pos_mask].astype(float)

    if len(s_pos) < 4:
        return df_result, false_mask

    mediana = float(s_pos.median())
    abs_dev = (s_pos - mediana).abs()
    mad = float(abs_dev.median())

    if mad > 0:
        m_scores = 0.6745 * abs_dev / mad
        pos_outliers = m_scores > limiar
    else:
        mean_ad = float(abs_dev.mean())
        if mean_ad == 0 or mediana <= 0:
            return df_result, false_mask
        m_scores = abs_dev / (1.253314 * mean_ad)
        pos_outliers = (m_scores > limiar) & ((abs_dev / mediana) > min_rel_diff_quando_mad_zero)

    mascara_outliers = pd.Series([False] * len(df_result), index=df_result.index)
    mascara_outliers.loc[s_pos.index] = pos_outliers

    total_outliers = int(mascara_outliers.sum())
    if total_outliers == 0 or total_outliers >= len(s_pos) * 0.5:
        return df_result, false_mask

    mascara_validos = valid_pos_mask & (~mascara_outliers)
    valor_referencia = float(valores_num.loc[mascara_validos].median())
    if pd.isna(valor_referencia):
        valor_referencia = mediana

    df_result.loc[mascara_outliers, coluna] = valor_referencia

    logger.info(
        "Outliers tratados (Modified Z-Score): %d valores em '%s' substituídos pela mediana %.4f",
        total_outliers,
        coluna,
        valor_referencia,
    )

    return df_result, mascara_outliers

