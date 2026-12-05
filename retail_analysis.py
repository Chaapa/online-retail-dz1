"""Загрузка транзакций и методы анализа продаж одного товара."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


UCI_ARCHIVE = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"
ARCHIVE_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
SALE_FIELDS = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]


def load_transactions(archive_path: Path | None = None) -> pd.DataFrame:
    """Прочитать исходный XLSX из архива UCI или из его локальной копии."""
    if archive_path is None:
        with urlopen(UCI_ARCHIVE, timeout=90) as response:
            archive_data = response.read()
    else:
        archive_data = archive_path.read_bytes()

    if hashlib.sha256(archive_data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Архив не совпадает с версией Online Retail, использованной в работе.")

    with ZipFile(BytesIO(archive_data)) as archive:
        with archive.open("Online Retail.xlsx") as workbook:
            return pd.read_excel(
                workbook, engine="openpyxl", dtype={"InvoiceNo": "string", "StockCode": "string"}
            )


def normalize_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Привести коды к строкам, даты к datetime, количество и цену к числам."""
    return raw.assign(
        InvoiceNo=raw["InvoiceNo"].astype("string").str.strip().str.upper().replace("", pd.NA),
        StockCode=raw["StockCode"].astype("string").str.strip().str.upper().replace("", pd.NA),
        InvoiceDate=pd.to_datetime(raw["InvoiceDate"], errors="coerce"),
        Quantity=pd.to_numeric(raw["Quantity"], errors="coerce"),
        UnitPrice=pd.to_numeric(raw["UnitPrice"], errors="coerce"),
    )


def select_paid_sales(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Отобрать оплаченные продажи и посчитать, сколько строк исключено по каждой причине."""
    invalid = rows[SALE_FIELDS].isna().any(axis=1)
    cancelled = rows["InvoiceNo"].str.startswith("C", na=False)
    nonpositive = rows["Quantity"].le(0) | rows["UnitPrice"].le(0)
    # Берём первую подходящую причину, чтобы каждая строка попала в одну категорию.
    reasons = ["Нет обязательного поля", "Отменённый счёт (C)", "Количество или цена ≤ 0", "Продажа"]
    status = np.select(
        [invalid.to_numpy(), cancelled.to_numpy(dtype=bool), nonpositive.to_numpy(dtype=bool)],
        reasons[:-1],
        default=reasons[-1],
    )
    audit = pd.Series(status).value_counts().reindex(reasons, fill_value=0)
    paid = rows.loc[status == reasons[-1]]
    return paid.assign(Date=paid["InvoiceDate"].dt.normalize()), audit


def build_daily_sales(
    rows: pd.DataFrame, paid: pd.DataFrame, stock_code: str
) -> pd.DataFrame:
    """Собрать дневные продажи, оставив пропуски за дни без записей по магазину."""
    dates = rows["InvoiceDate"].dt.normalize()
    calendar = pd.date_range(dates.min(), dates.max(), freq="D", name="date")
    store_lines = paid.groupby("Date").size().reindex(calendar, fill_value=0)
    sku_lines = paid.loc[paid["StockCode"].eq(stock_code)]
    if sku_lines.empty:
        raise ValueError(f"Для товара {stock_code} нет оплаченных продаж.")

    totals = sku_lines.groupby("Date")["Quantity"].sum().reindex(calendar, fill_value=0)
    return pd.DataFrame({
        "units": totals.where(store_lines.gt(0)).astype("Int64"),
        "store_paid_lines": store_lines,
    })


def aggregate_sales(daily: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Посчитать продажи за период и число дней с данными."""
    grouped = daily.groupby(daily.index.to_period(frequency))
    # Без этого параметра сумма периода без данных стала бы нулём.
    result = pd.DataFrame({
        "units": grouped["units"].sum(min_count=1),
        "observed_days": grouped["units"].count(),
        "days_in_dataset": grouped.size(),
    })
    result.index.name = "period"
    first_days = result.index.start_time
    last_days = result.index.end_time.normalize()
    result["period_start"] = first_days
    result["period_end"] = last_days
    result["complete_period"] = (first_days >= daily.index[0]) & (last_days <= daily.index[-1])
    return result


def upper_tukey_outliers(series: pd.Series) -> tuple[pd.Series, float]:
    """Вернуть порог Тьюки и значения выше него."""
    observed = series.dropna()
    q1, q3 = observed.quantile([0.25, 0.75])
    cutoff = float(q3 + 3 * (q3 - q1))
    return observed.loc[observed.gt(cutoff)], cutoff


def describe_sales(series: pd.Series) -> pd.Series:
    """Описать распределение продаж и посчитать нули и пропуски."""
    observed = series.dropna().astype(float)
    return pd.Series({
        "Периодов": len(series),
        "Без наблюдений": series.isna().sum(),
        "С нулевыми продажами": observed.eq(0).sum(),
        "Среднее": observed.mean(),
        "Q1": observed.quantile(0.25),
        "Медиана": observed.median(),
        "Q3": observed.quantile(0.75),
        "Стандартное отклонение": observed.std(),
        "Максимум": observed.max(),
    })


def continuous_daily_segments(series: pd.Series) -> list[pd.Series]:
    """Вернуть отрезки дневного ряда без пропусков, от длинных к коротким."""
    daily = series.asfreq("D")
    observed = daily.dropna()
    block_ids = daily.isna().cumsum().reindex(observed.index)
    parts = [part.asfreq("D") for _, part in observed.groupby(block_ids, sort=False)]
    return sorted(parts, key=len, reverse=True)


def decompose_daily(series: pd.Series, period: int = 7):
    """Разложить непрерывный дневной ряд методом робастной STL."""
    if len(series) < 2 * period or series.isna().any():
        raise ValueError("Для STL нужны как минимум два полных цикла без пропусков.")
    return STL(series.astype(float), period=period, robust=True).fit()


def component_strength(component: pd.Series, residual: pd.Series) -> float:
    """Оценить, насколько компонента увеличивает дисперсию относительно остатка."""
    variance = (component + residual).var()
    return max(0.0, 1.0 - residual.var() / variance) if variance > 0 else 0.0


def adjust_weekday_medians(series: pd.Series) -> pd.Series:
    """Выровнять медианы по дням недели, сохранив средний уровень интервала."""
    weekly_profile = series.groupby(series.index.dayofweek).transform("median")
    return series - (weekly_profile - weekly_profile.mean())


def stationarity_tests(series: pd.Series) -> pd.DataFrame:
    """ADF и KPSS с константой, без линейного детерминированного тренда."""
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if len(values) < 25 or not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ValueError("Тестам нужен непрерывный непостоянный ряд длиной от 25 точек.")

    adf_stat, adf_p, adf_lags, _, adf_critical, _ = adfuller(values, regression="c", autolag="AIC")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        kpss_stat, kpss_p, kpss_lags, kpss_critical = kpss(values, regression="c", nlags="auto")
    bounded = any(issubclass(item.category, InterpolationWarning) for item in caught)
    kpss_p_marker = {0.01: "≤", 0.10: "≥"}.get(kpss_p, "=") if bounded else "="

    return pd.DataFrame({
        "Статистика": [adf_stat, kpss_stat],
        "p (граница для KPSS)": [adf_p, kpss_p],
        "Отношение p к значению": ["=", kpss_p_marker],
        "Критическое значение 5%": [adf_critical["5%"], kpss_critical["5%"]],
        "Лаги": [adf_lags, kpss_lags],
        "H₀ отклоняется при 5%": [adf_p < 0.05, kpss_p < 0.05],
    }, index=pd.Index(["ADF", "KPSS"], name="Тест"))
