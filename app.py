from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st


def yen(value: float) -> str:
    return f"{value:,.0f}円"


def simulate(
    initial_amount: float,
    monthly_contribution: float,
    years: int,
    annual_return: float,
) -> pd.DataFrame:
    monthly_rate = (1 + annual_return / 100) ** (1 / 12) - 1
    months = years * 12

    balance = initial_amount
    principal = initial_amount

    rows = []

    for month in range(months + 1):
        year = month / 12

        rows.append(
            {
                "month": month,
                "year": year,
                "元本": principal,
                "資産額": balance,
                "運用益": balance - principal,
            }
        )

        if month == months:
            break

        balance *= 1 + monthly_rate
        balance += monthly_contribution
        principal += monthly_contribution

    return pd.DataFrame(rows)


def build_chart(df: pd.DataFrame) -> alt.Chart:
    chart_df = df[["year", "元本", "資産額"]].melt(
        id_vars="year",
        var_name="項目",
        value_name="金額",
    )

    return (
        alt.Chart(chart_df)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("year:Q", title="経過年数"),
            y=alt.Y("金額:Q", title="金額"),
            color=alt.Color("項目:N", title=""),
            tooltip=[
                alt.Tooltip("year:Q", title="年", format=".1f"),
                alt.Tooltip("項目:N", title="項目"),
                alt.Tooltip("金額:Q", title="金額", format=",.0f"),
            ],
        )
        .properties(height=320)
    )


def main() -> None:
    st.set_page_config(
        page_title="新NISAかんたんシミュレーター",
        page_icon="📈",
        layout="centered",
    )

    st.title("新NISAかんたんシミュレーター")
    st.caption("毎月いくら積み立てると、将来いくらになるかをざっくり試算できます。")

    st.markdown("### 入力")

    initial_amount = st.number_input(
        "最初に入れる金額",
        min_value=0,
        value=0,
        step=100_000,
        format="%d",
    )

    monthly_contribution = st.number_input(
        "毎月の積立額",
        min_value=0,
        value=50_000,
        step=10_000,
        format="%d",
    )

    years = st.slider(
        "運用年数",
        min_value=1,
        max_value=40,
        value=20,
        step=1,
    )

    annual_return = st.slider(
        "想定年率",
        min_value=0.0,
        max_value=15.0,
        value=5.0,
        step=0.5,
    )

    df = simulate(
        initial_amount=initial_amount,
        monthly_contribution=monthly_contribution,
        years=years,
        annual_return=annual_return,
    )

    final = df.iloc[-1]
    principal = final["元本"]
    balance = final["資産額"]
    profit = final["運用益"]

    st.markdown("### 結果")

    col1, col2, col3 = st.columns(3)

    col1.metric("元本", yen(principal))
    col2.metric("資産額", yen(balance))
    col3.metric("運用益", yen(profit))

    st.altair_chart(build_chart(df), use_container_width=True)

    st.markdown("### 結果の見方")
    st.info(
        f"{years}年間、毎月{yen(monthly_contribution)}を年率{annual_return:.1f}%で運用した場合、"
        f"元本は{yen(principal)}、資産額は約{yen(balance)}になります。"
        f"運用益は約{yen(profit)}です。"
    )

    with st.expander("詳しい前提を見る"):
        st.write(
            """
            - 毎月の積立は月末に行う前提です。
            - 税金は考慮していません。
            - 手数料は考慮していません。
            - 年率は毎年一定と仮定しています。
            - 実際の運用結果を保証するものではありません。
            """
        )

    st.caption(
        "本アプリは学習・試算目的のツールです。"
        "特定の金融商品を推奨するものではありません。"
        "投資判断はご自身の責任で行ってください。"
    )


if __name__ == "__main__":
    main()
