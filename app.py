from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


@dataclass(frozen=True)
class ProductPreset:
    name: str
    ticker_hint: str
    annual_return_mean: float
    annual_volatility: float
    annual_floor: float
    annual_cap: float
    description: str
    risk_label: str


@dataclass
class SimulationConfig:
    start_date: date
    years: int
    months: int
    contribution_years: int
    contribution_months: int
    initial_amount: float
    monthly_contribution: float
    annual_return: float
    contribution_timing: str
    tax_rate: float


@dataclass
class HistoricalAssumption:
    annual_return_mean: float
    annual_volatility: float
    annual_floor: float
    annual_cap: float


PRODUCT_PRESETS: dict[str, ProductPreset] = {
    "オルカン": ProductPreset("オルカン", "MSCI ACWI / eMAXIS Slim 全世界株式", 8.3, 15.4, -65.1, 49.3, "世界株の広い分散を前提にした標準ケース。", "標準"),
    "全米株": ProductPreset("全米株", "CRSP US Total Market / VTI系", 10.0, 18.0, -56.0, 57.0, "米国株全体。オルカンより集中で値動きもやや大きい想定。", "やや攻め"),
    "S&P500": ProductPreset("S&P500", "S&P 500 / eMAXIS Slim 米国株式", 10.2, 17.0, -51.0, 54.0, "大型米国株の王道。", "やや攻め"),
    "先進国株": ProductPreset("先進国株", "MSCI World", 8.4, 15.8, -65.0, 54.0, "新興国を除く世界株。", "標準"),
    "新興国株": ProductPreset("新興国株", "MSCI Emerging Markets", 8.5, 20.0, -65.4, 55.0, "成長期待はあるが値動きは大きい想定。", "攻め"),
    "NASDAQ100": ProductPreset("NASDAQ100", "NDX / QQQ系", 13.0, 25.0, -50.0, 85.0, "大型ハイテク寄り。上も下も大きい。", "攻め"),
    "FANG+集中": ProductPreset("FANG+集中", "NYSE FANG+ 相当", 15.0, 32.0, -60.0, 95.0, "巨大グロース集中のかなり攻めた仮説。", "かなり攻め"),
    "半導体": ProductPreset("半導体", "SOX / 半導体セクター相当", 14.0, 35.0, -58.0, 110.0, "景気循環で振れやすい前提。", "かなり攻め"),
    "レバナス": ProductPreset("レバナス", "NASDAQ100 2倍近辺のイメージ", 18.0, 45.0, -85.0, 160.0, "かなり強気の仮説。ボラティリティ・ドラッグも大きい。", "超攻め"),
    "カスタム": ProductPreset("カスタム", "手動入力", 8.3, 15.4, -65.1, 49.3, "数値を自由に上書きするモード。", "任意"),
}


def total_months(config: SimulationConfig) -> int:
    return config.years * 12 + config.months


def total_contribution_months(config: SimulationConfig) -> int:
    return min(total_months(config), config.contribution_years * 12 + config.contribution_months)


def format_period(months: int) -> str:
    years, remaining_months = divmod(months, 12)
    return f"{years}年 {remaining_months}か月"


def contribution_active(config: SimulationConfig, month_index: int) -> bool:
    return 1 <= month_index <= total_contribution_months(config)


def calculate_after_tax_values(
    balance: float | np.ndarray,
    principal: float | np.ndarray,
    tax_rate: float,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    taxable_profit = np.maximum(balance - principal, 0)
    tax = taxable_profit * (tax_rate / 100)
    after_tax_balance = balance - tax
    after_tax_profit = after_tax_balance - principal
    return after_tax_balance, after_tax_profit, tax


def add_contribution(
    balance: float | np.ndarray,
    principal: float | np.ndarray,
    amount: float,
) -> tuple[float | np.ndarray, float | np.ndarray, float]:
    if amount <= 0:
        return balance, principal, 0.0
    return balance + amount, principal + amount, amount


def simulate_fixed(config: SimulationConfig) -> pd.DataFrame:
    months = total_months(config)
    monthly_rate = (1 + config.annual_return / 100) ** (1 / 12) - 1
    balance = 0.0
    principal = 0.0
    records: list[dict[str, float | int | pd.Timestamp]] = []

    for month_index in range(months + 1):
        current_date = pd.Timestamp(config.start_date) + pd.DateOffset(months=month_index)
        contribution = 0.0
        growth = 0.0

        if month_index == 0:
            balance, principal, contribution = add_contribution(balance, principal, config.initial_amount)
        else:
            if config.contribution_timing == "月初" and contribution_active(config, month_index):
                balance, principal, contribution = add_contribution(balance, principal, config.monthly_contribution)

            before_growth = balance
            balance *= 1 + monthly_rate
            growth = balance - before_growth

            if config.contribution_timing == "月末" and contribution_active(config, month_index):
                balance, principal, added = add_contribution(balance, principal, config.monthly_contribution)
                contribution += added

        after_tax_balance, after_tax_profit, estimated_tax = calculate_after_tax_values(balance, principal, config.tax_rate)

        records.append(
            {
                "month_index": month_index,
                "date": current_date,
                "principal": round(principal, 2),
                "profit": round(balance - principal, 2),
                "balance": round(balance, 2),
                "after_tax_profit": round(float(after_tax_profit), 2),
                "after_tax_balance": round(float(after_tax_balance), 2),
                "estimated_tax": round(float(estimated_tax), 2),
                "contribution": round(contribution, 2),
                "growth": round(growth, 2),
            }
        )

    return pd.DataFrame(records)


def build_annual_return_series(
    config: SimulationConfig,
    assumption: HistoricalAssumption,
    simulation_count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    years = max(config.years + (1 if config.months > 0 else 0), 1)
    annual_returns = rng.normal(
        loc=assumption.annual_return_mean / 100,
        scale=assumption.annual_volatility / 100,
        size=(simulation_count, years),
    )
    return np.clip(annual_returns, assumption.annual_floor / 100, assumption.annual_cap / 100)


def summarise_percentiles(
    month_index: int,
    current_date: pd.Timestamp,
    balances: np.ndarray,
    principals: np.ndarray,
    after_tax_balances: np.ndarray,
    taxes: np.ndarray,
    contribution: float,
    growth: float,
) -> dict[str, float | int | pd.Timestamp]:
    profits = balances - principals
    after_tax_profits = after_tax_balances - principals
    return {
        "month_index": month_index,
        "date": current_date,
        "principal": float(np.percentile(principals, 50)),
        "balance_p10": float(np.percentile(balances, 10)),
        "balance_p50": float(np.percentile(balances, 50)),
        "balance_p90": float(np.percentile(balances, 90)),
        "after_tax_balance_p10": float(np.percentile(after_tax_balances, 10)),
        "after_tax_balance_p50": float(np.percentile(after_tax_balances, 50)),
        "after_tax_balance_p90": float(np.percentile(after_tax_balances, 90)),
        "profit_p10": float(np.percentile(profits, 10)),
        "profit_p50": float(np.percentile(profits, 50)),
        "profit_p90": float(np.percentile(profits, 90)),
        "after_tax_profit_p10": float(np.percentile(after_tax_profits, 10)),
        "after_tax_profit_p50": float(np.percentile(after_tax_profits, 50)),
        "after_tax_profit_p90": float(np.percentile(after_tax_profits, 90)),
        "estimated_tax_p50": float(np.percentile(taxes, 50)),
        "contribution": float(contribution),
        "growth": float(growth),
    }


def simulate_historical_paths(
    config: SimulationConfig,
    assumption: HistoricalAssumption,
    simulation_count: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    months = total_months(config)
    annual_return_paths = build_annual_return_series(config, assumption, simulation_count, seed)
    balances = np.zeros(simulation_count, dtype=float)
    principals = np.zeros(simulation_count, dtype=float)
    dates = [pd.Timestamp(config.start_date) + pd.DateOffset(months=i) for i in range(months + 1)]
    percentile_records: list[dict[str, float | int | pd.Timestamp]] = []

    balances, principals, initial_contribution = add_contribution(balances, principals, config.initial_amount)
    after_tax_balances, _, taxes = calculate_after_tax_values(balances, principals, config.tax_rate)
    percentile_records.append(
        summarise_percentiles(0, dates[0], balances, principals, after_tax_balances, taxes, initial_contribution, 0.0)
    )

    for month_index in range(1, months + 1):
        year_index = min((month_index - 1) // 12, annual_return_paths.shape[1] - 1)
        monthly_rates = np.power(1 + annual_return_paths[:, year_index], 1 / 12) - 1
        contribution = 0.0

        if config.contribution_timing == "月初" and contribution_active(config, month_index):
            balances, principals, contribution = add_contribution(balances, principals, config.monthly_contribution)

        before_growth = balances.copy()
        balances = balances * (1 + monthly_rates)
        growth = balances - before_growth

        if config.contribution_timing == "月末" and contribution_active(config, month_index):
            balances, principals, added = add_contribution(balances, principals, config.monthly_contribution)
            contribution += added

        after_tax_balances, _, taxes = calculate_after_tax_values(balances, principals, config.tax_rate)

        percentile_records.append(
            summarise_percentiles(
                month_index,
                dates[month_index],
                balances,
                principals,
                after_tax_balances,
                taxes,
                contribution,
                float(np.median(growth)),
            )
        )

    final_distribution = pd.DataFrame(
        {
            "balance": balances,
            "principal": principals,
            "profit": balances - principals,
            "after_tax_balance": after_tax_balances,
            "after_tax_profit": after_tax_balances - principals,
            "estimated_tax": taxes,
        }
    )
    return pd.DataFrame(percentile_records), final_distribution


def build_fixed_chart(data: pd.DataFrame) -> alt.Chart:
    chart_data = data[["date", "balance", "after_tax_balance", "principal"]].melt(
        id_vars="date", var_name="series", value_name="amount"
    )
    chart_data["series"] = chart_data["series"].replace(
        {"balance": "資産残高", "after_tax_balance": "税引後資産", "principal": "元本"}
    )
    return (
        alt.Chart(chart_data)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("date:T", title="日付"),
            y=alt.Y("amount:Q", title="金額（円）"),
            color=alt.Color(
                "series:N",
                title="系列",
                scale=alt.Scale(
                    domain=["資産残高", "税引後資産", "元本"],
                    range=["#0f766e", "#2563eb", "#f59e0b"],
                ),
            ),
            tooltip=[
                alt.Tooltip("yearmonth(date):T", title="年月"),
                alt.Tooltip("series:N", title="系列"),
                alt.Tooltip("amount:Q", title="金額", format=",.0f"),
            ],
        )
        .properties(height=420)
    )


def build_historical_chart(data: pd.DataFrame) -> alt.Chart:
    band = (
        alt.Chart(data)
        .mark_area(opacity=0.18, color="#0f766e")
        .encode(
            x=alt.X("date:T", title="日付"),
            y=alt.Y("balance_p10:Q", title="金額（円）"),
            y2="balance_p90:Q",
            tooltip=[
                alt.Tooltip("yearmonth(date):T", title="年月"),
                alt.Tooltip("balance_p10:Q", title="悲観 10%", format=",.0f"),
                alt.Tooltip("balance_p50:Q", title="中央値", format=",.0f"),
                alt.Tooltip("balance_p90:Q", title="楽観 90%", format=",.0f"),
                alt.Tooltip("principal:Q", title="元本", format=",.0f"),
            ],
        )
    )
    median_line = alt.Chart(data).mark_line(color="#0f766e", strokeWidth=3).encode(x="date:T", y="balance_p50:Q")
    after_tax_line = alt.Chart(data).mark_line(color="#2563eb", strokeWidth=3).encode(x="date:T", y="after_tax_balance_p50:Q")
    principal_line = (
        alt.Chart(data).mark_line(color="#f59e0b", strokeWidth=2, strokeDash=[6, 4]).encode(x="date:T", y="principal:Q")
    )
    return (band + median_line + after_tax_line + principal_line).properties(height=420)


def build_compare_fixed_chart(results: dict[str, pd.DataFrame]) -> alt.Chart:
    chart_data = pd.concat(
        [result[["date", "balance"]].assign(strategy=name) for name, result in results.items()],
        ignore_index=True,
    )
    return (
        alt.Chart(chart_data)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("date:T", title="日付"),
            y=alt.Y("balance:Q", title="資産残高（円）"),
            color=alt.Color(
                "strategy:N",
                title="投資方法",
                scale=alt.Scale(domain=["一括投資", "積み立て投資"], range=["#0f766e", "#2563eb"]),
            ),
            tooltip=[
                alt.Tooltip("yearmonth(date):T", title="年月"),
                alt.Tooltip("strategy:N", title="投資方法"),
                alt.Tooltip("balance:Q", title="資産残高", format=",.0f"),
            ],
        )
        .properties(height=420)
    )


def build_compare_historical_chart(results: dict[str, pd.DataFrame]) -> alt.Chart:
    chart_data = pd.concat(
        [result[["date", "balance_p50"]].assign(strategy=name) for name, result in results.items()],
        ignore_index=True,
    )
    return (
        alt.Chart(chart_data)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("date:T", title="日付"),
            y=alt.Y("balance_p50:Q", title="中央値の資産残高（円）"),
            color=alt.Color(
                "strategy:N",
                title="投資方法",
                scale=alt.Scale(domain=["一括投資", "積み立て投資"], range=["#0f766e", "#2563eb"]),
            ),
            tooltip=[
                alt.Tooltip("yearmonth(date):T", title="年月"),
                alt.Tooltip("strategy:N", title="投資方法"),
                alt.Tooltip("balance_p50:Q", title="中央値", format=",.0f"),
            ],
        )
        .properties(height=420)
    )


def format_yen(value: float) -> str:
    return f"{value:,.0f} 円"


def build_yearly_table(data: pd.DataFrame, date_column: str) -> pd.DataFrame:
    yearly = data[data[date_column].dt.month == data.iloc[0][date_column].month].copy()
    if data.iloc[-1][date_column] not in set(yearly[date_column]):
        yearly = pd.concat([yearly, data.tail(1)], ignore_index=True)
    return yearly


def build_comparison_configs(config: SimulationConfig) -> dict[str, SimulationConfig]:
    contribution_months = total_contribution_months(config)
    total_budget = config.initial_amount + config.monthly_contribution * contribution_months
    installment_amount = 0.0 if contribution_months == 0 else total_budget / contribution_months
    return {
        "一括投資": SimulationConfig(
            config.start_date,
            config.years,
            config.months,
            0,
            0,
            total_budget,
            0.0,
            config.annual_return,
            config.contribution_timing,
            config.tax_rate,
        ),
        "積み立て投資": SimulationConfig(
            config.start_date,
            config.years,
            config.months,
            config.contribution_years,
            config.contribution_months,
            0.0,
            installment_amount,
            config.annual_return,
            config.contribution_timing,
            config.tax_rate,
        ),
    }


def build_comparison_summary_table(final_rows: dict[str, pd.Series]) -> pd.DataFrame:
    table = pd.DataFrame(
        [
            {
                "投資方法": name,
                "元本": row["principal"],
                "最終資産": row["balance"],
                "税引後資産": row["after_tax_balance"],
                "損益": row["profit"],
                "税引後損益": row["after_tax_profit"],
                "想定税額": row["estimated_tax"],
            }
            for name, row in final_rows.items()
        ]
    )
    table["損益率（%）"] = np.where(table["元本"] == 0, 0.0, table["損益"] / table["元本"] * 100)
    table["税引後損益率（%）"] = np.where(table["元本"] == 0, 0.0, table["税引後損益"] / table["元本"] * 100)
    return table


def render_preset_summary(preset: ProductPreset) -> None:
    st.caption(f"{preset.name} | {preset.ticker_hint} | リスク感: {preset.risk_label} | {preset.description}")


def main() -> None:
    st.set_page_config(page_title="投資シミュレーター", page_icon="📈", layout="wide")
    st.title("投資シミュレーター")
    st.caption("商品ごとの仮説を切り替えながら、固定年率・歴史レンジ・一括投資と積み立ての差を見られます。")

    with st.sidebar:
        st.header("基本条件")
        product_name = st.selectbox("商品プリセット", options=list(PRODUCT_PRESETS.keys()), index=0)
        preset = PRODUCT_PRESETS[product_name]
        render_preset_summary(preset)

        simulation_mode = st.radio("シミュレーション方式", options=["固定年率", "歴史レンジ"])
        comparison_mode = st.radio("表示モード", options=["通常", "一括 vs 積み立て比較"])
        start_date = st.date_input("開始日", value=date.today().replace(day=1))
        years = st.number_input("運用年数", min_value=0, max_value=50, value=20, step=1)
        months = st.number_input("追加月数", min_value=0, max_value=11, value=0, step=1)
        initial_amount = st.number_input("初期投資額（円）", min_value=0, value=1_000_000, step=100_000)
        monthly_contribution = st.number_input("毎月の積立額（円）", min_value=0, value=50_000, step=10_000)
        contribution_years = st.number_input("積立年数", min_value=0, max_value=50, value=int(years), step=1)
        contribution_months = st.number_input("積立追加月数", min_value=0, max_value=11, value=0, step=1)
        contribution_timing = st.radio("積立タイミング", options=["月初", "月末"], horizontal=True)

        st.header("税金")
        tax_mode = st.radio("課税区分", options=["NISA/非課税", "課税口座（20.315%）", "カスタム"], index=1)
        tax_rate = 0.0 if tax_mode == "NISA/非課税" else 20.315
        if tax_mode == "カスタム":
            tax_rate = st.number_input("税率（%）", min_value=0.0, max_value=50.0, value=20.315, step=0.001, format="%.3f")

        annual_return = preset.annual_return_mean
        annual_volatility = preset.annual_volatility
        annual_floor = preset.annual_floor
        annual_cap = preset.annual_cap
        simulation_count = 2000
        seed = 42

        if simulation_mode == "固定年率":
            annual_return = st.number_input("想定年率（%）", min_value=-99.0, max_value=150.0, value=float(preset.annual_return_mean), step=0.1)
        else:
            st.header("歴史レンジ仮説")
            st.caption("プリセット値は長期指数の傾向をざっくり反映した仮説です。特に攻めた商品はブレが大きくなります。")
            annual_return = st.number_input("平均リターン（%）", min_value=-20.0, max_value=50.0, value=float(preset.annual_return_mean), step=0.1)
            annual_volatility = st.number_input("年率ボラティリティ（%）", min_value=1.0, max_value=80.0, value=float(preset.annual_volatility), step=0.1)
            annual_floor = st.number_input("1年の下限リターン（%）", min_value=-99.0, max_value=0.0, value=float(preset.annual_floor), step=0.1)
            annual_cap = st.number_input("1年の上限リターン（%）", min_value=0.0, max_value=300.0, value=float(preset.annual_cap), step=0.1)
            simulation_count = st.slider("シミュレーション本数", min_value=200, max_value=10000, value=2000, step=200)
            seed = st.number_input("乱数シード", min_value=0, max_value=999999, value=42, step=1)

    config = SimulationConfig(
        start_date,
        int(years),
        int(months),
        int(contribution_years),
        int(contribution_months),
        float(initial_amount),
        float(monthly_contribution),
        float(annual_return),
        contribution_timing,
        float(tax_rate),
    )
    effective_contribution_period = format_period(total_contribution_months(config))
    if total_months(config) == 0:
        st.warning("運用期間が 0 か月です。1 か月以上にしてください。")
        return
    if total_contribution_months(config) < (config.contribution_years * 12 + config.contribution_months):
        st.warning("積立期間が運用期間を超えているため、運用期間に合わせて切り詰めています。")

    comparison_configs = build_comparison_configs(config) if comparison_mode == "一括 vs 積み立て比較" else None
    if comparison_configs is not None:
        st.info("比較モードでは、総投資額を一定にして、開始時に全額入れる場合と期間中に均等積み立てする場合を比べます。")

    if simulation_mode == "固定年率":
        if comparison_configs is not None:
            comparison_results = {name: simulate_fixed(compare_config) for name, compare_config in comparison_configs.items()}
            final_rows = {name: result.iloc[-1] for name, result in comparison_results.items()}
            summary = build_comparison_summary_table(final_rows)
            gap = final_rows["一括投資"]["balance"] - final_rows["積み立て投資"]["balance"]
            after_tax_gap = final_rows["一括投資"]["after_tax_balance"] - final_rows["積み立て投資"]["after_tax_balance"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("一括投資の最終資産", format_yen(final_rows["一括投資"]["balance"]))
            c2.metric("積み立ての最終資産", format_yen(final_rows["積み立て投資"]["balance"]))
            c3.metric("税引後の差額", format_yen(after_tax_gap))
            c4.metric("総投資額", format_yen(comparison_configs["一括投資"].initial_amount))

            st.altair_chart(build_compare_fixed_chart(comparison_results), use_container_width=True)
            left_col, right_col = st.columns([0.95, 1.05])
            with left_col:
                st.subheader("比較条件")
                st.write(
                    f"""
                    - 商品: `{preset.name}`
                    - 開始日: `{config.start_date:%Y-%m-%d}`
                    - 運用期間: `{config.years}年 {config.months}か月`
                    - 積立期間: `{effective_contribution_period}`
                    - 想定年率: `{config.annual_return:.2f} %`
                    - 積立タイミング: `{config.contribution_timing}`
                    - 税率: `{config.tax_rate:.3f} %`
                    """
                )
                st.dataframe(
                    summary.style.format(
                        {
                            "元本": "{:,.0f}",
                            "最終資産": "{:,.0f}",
                            "税引後資産": "{:,.0f}",
                            "損益": "{:,.0f}",
                            "税引後損益": "{:,.0f}",
                            "想定税額": "{:,.0f}",
                            "損益率（%）": "{:.1f}",
                            "税引後損益率（%）": "{:.1f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            with right_col:
                yearly_table = pd.concat(
                    [build_yearly_table(result, "date")[["date", "balance", "after_tax_balance"]].assign(投資方法=name) for name, result in comparison_results.items()],
                    ignore_index=True,
                )
                st.subheader("年次比較")
                st.dataframe(
                    yearly_table.rename(columns={"date": "日付", "balance": "資産残高", "after_tax_balance": "税引後資産"}).style.format({"資産残高": "{:,.0f}", "税引後資産": "{:,.0f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            return

        result = simulate_fixed(config)
        final_row = result.iloc[-1]
        profit_ratio = 0.0 if final_row["principal"] == 0 else final_row["profit"] / final_row["principal"] * 100
        after_tax_profit_ratio = 0.0 if final_row["principal"] == 0 else final_row["after_tax_profit"] / final_row["principal"] * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最終資産", format_yen(final_row["balance"]))
        c2.metric("税引後資産", format_yen(final_row["after_tax_balance"]))
        c3.metric("元本", format_yen(final_row["principal"]))
        c4.metric("想定税額", format_yen(final_row["estimated_tax"]))

        st.altair_chart(build_fixed_chart(result), use_container_width=True)
        left_col, right_col = st.columns([0.9, 1.1])
        with left_col:
            st.subheader("設定条件")
            st.write(
                f"""
                - 商品: `{preset.name}`
                - 開始日: `{config.start_date:%Y-%m-%d}`
                - 運用期間: `{config.years}年 {config.months}か月`
                - 積立期間: `{effective_contribution_period}`
                - 初期投資額: `{config.initial_amount:,.0f} 円`
                - 毎月積立額: `{config.monthly_contribution:,.0f} 円`
                - 想定年率: `{config.annual_return:.2f} %`
                - 積立タイミング: `{config.contribution_timing}`
                - 税率: `{config.tax_rate:.3f} %`
                - 損益率: `{profit_ratio:.1f} %`
                - 税引後損益率: `{after_tax_profit_ratio:.1f} %`
                """
            )
            yearly = build_yearly_table(result, "date")
            st.subheader("年次サマリー")
            st.dataframe(
                yearly[["date", "principal", "profit", "after_tax_profit", "balance", "after_tax_balance", "estimated_tax"]]
                .rename(columns={"date": "日付", "principal": "元本", "profit": "損益", "after_tax_profit": "税引後損益", "balance": "資産残高", "after_tax_balance": "税引後資産", "estimated_tax": "想定税額"})
                .style.format({"元本": "{:,.0f}", "損益": "{:,.0f}", "税引後損益": "{:,.0f}", "資産残高": "{:,.0f}", "税引後資産": "{:,.0f}", "想定税額": "{:,.0f}"}),
                use_container_width=True,
                hide_index=True,
            )
        with right_col:
            st.subheader("月次詳細")
            st.dataframe(
                result.rename(columns={"month_index": "経過月", "date": "日付", "principal": "元本", "profit": "損益", "after_tax_profit": "税引後損益", "balance": "資産残高", "after_tax_balance": "税引後資産", "estimated_tax": "想定税額", "contribution": "当月積立", "growth": "当月運用益"})
                .style.format({"元本": "{:,.0f}", "損益": "{:,.0f}", "税引後損益": "{:,.0f}", "資産残高": "{:,.0f}", "税引後資産": "{:,.0f}", "想定税額": "{:,.0f}", "当月積立": "{:,.0f}", "当月運用益": "{:,.0f}"}),
                use_container_width=True,
                hide_index=True,
            )
        return

    assumption = HistoricalAssumption(float(annual_return), float(annual_volatility), float(annual_floor), float(annual_cap))

    if comparison_configs is not None:
        percentile_results: dict[str, pd.DataFrame] = {}
        final_distributions: dict[str, pd.DataFrame] = {}
        for name, compare_config in comparison_configs.items():
            percentile_result, final_distribution = simulate_historical_paths(compare_config, assumption, simulation_count, int(seed))
            percentile_results[name] = percentile_result
            final_distributions[name] = final_distribution

        final_rows = {name: result.iloc[-1] for name, result in percentile_results.items()}
        loss_probabilities = {name: (dist["balance"] < dist["principal"]).mean() * 100 for name, dist in final_distributions.items()}
        after_tax_loss_probabilities = {name: (dist["after_tax_balance"] < dist["principal"]).mean() * 100 for name, dist in final_distributions.items()}
        gap = final_rows["一括投資"]["balance_p50"] - final_rows["積み立て投資"]["balance_p50"]
        after_tax_gap = final_rows["一括投資"]["after_tax_balance_p50"] - final_rows["積み立て投資"]["after_tax_balance_p50"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("一括投資の中央値", format_yen(final_rows["一括投資"]["balance_p50"]))
        c2.metric("積み立ての中央値", format_yen(final_rows["積み立て投資"]["balance_p50"]))
        c3.metric("税引後中央値の差", format_yen(after_tax_gap))
        c4.metric("総投資額", format_yen(comparison_configs["一括投資"].initial_amount))

        st.altair_chart(build_compare_historical_chart(percentile_results), use_container_width=True)
        left_col, right_col = st.columns([0.95, 1.05])
        with left_col:
            st.subheader("比較条件")
            st.write(
                f"""
                - 商品: `{preset.name}`
                - 開始日: `{config.start_date:%Y-%m-%d}`
                - 運用期間: `{config.years}年 {config.months}か月`
                - 積立期間: `{effective_contribution_period}`
                - 平均リターン: `{assumption.annual_return_mean:.1f} %`
                - 年率ボラティリティ: `{assumption.annual_volatility:.1f} %`
                - 年次レンジ: `{assumption.annual_floor:.1f} %` から `{assumption.annual_cap:.1f} %`
                - 税率: `{config.tax_rate:.3f} %`
                """
            )
            compare_table = pd.DataFrame(
                [
                    {
                        "投資方法": name,
                        "元本": row["principal"],
                        "中央値": row["balance_p50"],
                        "税引後中央値": row["after_tax_balance_p50"],
                        "悲観 10%": row["balance_p10"],
                        "楽観 90%": row["balance_p90"],
                        "想定税額中央値": row["estimated_tax_p50"],
                        "元本割れ確率（%）": loss_probabilities[name],
                        "税引後元本割れ確率（%）": after_tax_loss_probabilities[name],
                    }
                    for name, row in final_rows.items()
                ]
            )
            st.dataframe(compare_table.style.format({"元本": "{:,.0f}", "中央値": "{:,.0f}", "税引後中央値": "{:,.0f}", "悲観 10%": "{:,.0f}", "楽観 90%": "{:,.0f}", "想定税額中央値": "{:,.0f}", "元本割れ確率（%）": "{:.1f}", "税引後元本割れ確率（%）": "{:.1f}"}), use_container_width=True, hide_index=True)
        with right_col:
            yearly_table = pd.concat(
                [build_yearly_table(result, "date")[["date", "balance_p50", "after_tax_balance_p50"]].assign(投資方法=name) for name, result in percentile_results.items()],
                ignore_index=True,
            )
            st.subheader("年次中央値比較")
            st.dataframe(yearly_table.rename(columns={"date": "日付", "balance_p50": "中央値", "after_tax_balance_p50": "税引後中央値"}).style.format({"中央値": "{:,.0f}", "税引後中央値": "{:,.0f}"}), use_container_width=True, hide_index=True)
        return

    percentile_result, final_distribution = simulate_historical_paths(config, assumption, simulation_count, int(seed))
    final_row = percentile_result.iloc[-1]
    loss_probability = (final_distribution["balance"] < final_distribution["principal"]).mean() * 100
    after_tax_loss_probability = (final_distribution["after_tax_balance"] < final_distribution["principal"]).mean() * 100
    target_probability = (final_distribution["balance"] >= final_distribution["principal"] * 2).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("悲観 10%", format_yen(final_row["balance_p10"]))
    c2.metric("中央値", format_yen(final_row["balance_p50"]))
    c3.metric("税引後中央値", format_yen(final_row["after_tax_balance_p50"]))
    c4.metric("税引後元本割れ確率", f"{after_tax_loss_probability:.1f} %")

    st.altair_chart(build_historical_chart(percentile_result), use_container_width=True)
    left_col, right_col = st.columns([0.95, 1.05])
    with left_col:
        st.subheader("仮説と見方")
        st.write(
            f"""
            - 商品: `{preset.name}`
            - 開始日: `{config.start_date:%Y-%m-%d}`
            - 運用期間: `{config.years}年 {config.months}か月`
            - 積立期間: `{effective_contribution_period}`
            - 初期投資額: `{config.initial_amount:,.0f} 円`
            - 毎月積立額: `{config.monthly_contribution:,.0f} 円`
            - 積立タイミング: `{config.contribution_timing}`
            - 平均リターン: `{assumption.annual_return_mean:.1f} %`
            - 年率ボラティリティ: `{assumption.annual_volatility:.1f} %`
            - 年次レンジ: `{assumption.annual_floor:.1f} %` から `{assumption.annual_cap:.1f} %`
            - 税率: `{config.tax_rate:.3f} %`
            - 元本2倍以上になる確率: `{target_probability:.1f} %`
            - 元本割れ確率: `{loss_probability:.1f} %`
            """
        )
        st.info("プリセットは将来予測ではなく、過去の傾向をざっくり反映した仮説です。攻めた商品ほどブレが大きくなります。")
        yearly = build_yearly_table(percentile_result, "date")
        st.subheader("年次レンジ")
        st.dataframe(
            yearly[["date", "principal", "balance_p10", "balance_p50", "after_tax_balance_p50", "balance_p90", "estimated_tax_p50"]]
            .rename(columns={"date": "日付", "principal": "元本", "balance_p10": "悲観 10%", "balance_p50": "中央値", "after_tax_balance_p50": "税引後中央値", "balance_p90": "楽観 90%", "estimated_tax_p50": "想定税額中央値"})
            .style.format({"元本": "{:,.0f}", "悲観 10%": "{:,.0f}", "中央値": "{:,.0f}", "税引後中央値": "{:,.0f}", "楽観 90%": "{:,.0f}", "想定税額中央値": "{:,.0f}"}),
            use_container_width=True,
            hide_index=True,
        )
    with right_col:
        st.subheader("月次レンジ")
        st.dataframe(
            percentile_result.rename(columns={"month_index": "経過月", "date": "日付", "principal": "元本", "balance_p10": "資産残高 10%", "balance_p50": "資産残高 中央値", "after_tax_balance_p50": "税引後資産 中央値", "balance_p90": "資産残高 90%", "profit_p10": "損益 10%", "profit_p50": "損益 中央値", "after_tax_profit_p50": "税引後損益 中央値", "profit_p90": "損益 90%", "estimated_tax_p50": "想定税額中央値", "contribution": "当月積立", "growth": "当月運用益中央値"})
            .style.format({"元本": "{:,.0f}", "資産残高 10%": "{:,.0f}", "資産残高 中央値": "{:,.0f}", "税引後資産 中央値": "{:,.0f}", "資産残高 90%": "{:,.0f}", "損益 10%": "{:,.0f}", "損益 中央値": "{:,.0f}", "税引後損益 中央値": "{:,.0f}", "損益 90%": "{:,.0f}", "想定税額中央値": "{:,.0f}", "当月積立": "{:,.0f}", "当月運用益中央値": "{:,.0f}"}),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
