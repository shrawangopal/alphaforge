from __future__ import annotations
    latest_row = feat_df.iloc[[-1]][cols]
    pred = float(predictor.predict(latest_row)[0]
    predictions[ticker] = pred
    model_metrics.append({"ticker": ticker, **metrics, "predicted_forward_return": pred})
    latest_features_table.append({"ticker": ticker, **latest_row.iloc[0].to_dict()})

    pred_series = pd.Series(predictions).sort_values(ascending=False)
    returns_df = prices[selected_tickers].pct_change().dropna().copy()

    st.info("Optimizing portfolio...")
    weights = optimize_portfolio(
        expected_returns=pred_series,
        returns_df=returns_df,
        min_weight=MIN_WEIGHT,
        max_weight=MAX_WEIGHT,
        risk_free_rate=RISK_FREE_RATE,
    ).sort_values(ascending=False)

    portfolio_rets = compute_portfolio_returns(returns_df, weights)
    risk_summary = summarize_risk(portfolio_rets, RISK_FREE_RATE)

    backtest_df = backtest_static_portfolio(prices[selected_tickers], weights)
    benchmark_df = benchmark_series(prices, benchmark)
    combined = backtest_df.join(benchmark_df, how="inner")

    col1, col2, col3 = st.columns(3)
    col1.metric("Annual Return", f"{risk_summary['annual_return']:.2%}")
    col2.metric("Annual Volatility", f"{risk_summary['annual_volatility']:.2%}")
    col3.metric("Sharpe Ratio", f"{risk_summary['sharpe_ratio']:.2f}")

    col4, col5, col6 = st.columns(3)
    col4.metric("VaR 95%", f"{risk_summary['var_95']:.2%}")
    col5.metric("Expected Shortfall 95%", f"{risk_summary['expected_shortfall_95']:.2%}")
    col6.metric("Max Drawdown", f"{risk_summary['max_drawdown']:.2%}")

    st.subheader("Predicted Forward Returns")
    st.dataframe(pd.DataFrame(pred_series, columns=["predicted_forward_return"]).style.format("{:.4%}"), use_container_width=True)

    st.subheader("Optimized Portfolio Weights")
    weight_df = pd.DataFrame(weights, columns=["weight"])
    st.dataframe(weight_df.style.format("{:.2%}"), use_container_width=True)

    fig_weights = px.bar(weight_df.reset_index(), x="index", y="weight", title="Portfolio Allocation")
    st.plotly_chart(fig_weights, use_container_width=True)

    st.subheader("Model Performance by Asset")
    metrics_df = pd.DataFrame(model_metrics).sort_values("predicted_forward_return", ascending=False)
    st.dataframe(metrics_df.style.format({"rmse": "{:.4f}", "r2": "{:.4f}", "predicted_forward_return": "{:.4%}"}), use_container_width=True)

    st.subheader("Backtest vs Benchmark")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=combined.index, y=combined["portfolio_cumulative"], mode="lines", name="AlphaForge Portfolio"))
    fig.add_trace(go.Scatter(x=combined.index, y=combined["benchmark_cumulative"], mode="lines", name=benchmark))
    fig.update_layout(title="Cumulative Performance", xaxis_title="Date", yaxis_title="Growth of $1")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latest Feature Snapshot")
    st.dataframe(pd.DataFrame(latest_features_table).set_index("ticker"), use_container_width=True)

else:
    st.info("Choose your settings on the left and click 'Run AlphaForge'.")
