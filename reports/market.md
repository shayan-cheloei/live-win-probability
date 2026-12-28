# Model vs. bookmaker odds (test set, 304 matches)

## Kick-off forecasts

| Forecast | Log loss | Brier | RPS | Accuracy |
|---|---|---|---|---|
| Prior (training-set rates) | 1.0485 | 0.6318 | 0.2278 | 49.7% |
| Our model (Elo, no market data) | 0.9844 | 0.5851 | 0.2056 | 53.0% |
| Bet365, days before | 0.9399 | 0.5557 | 0.1919 | 57.2% |
| Pinnacle, days before | 0.9404 | 0.5559 | 0.1921 | 57.2% |
| Pinnacle, at kick-off (closing) | 0.9376 | 0.5545 | 0.1913 | 56.6% |

## In-play forecasts, every minute

| Model | Log loss | Brier | RPS | pre-match | 1-30 | 31-60 | 61-90 | 90+ |
|---|---|---|---|---|---|---|---|---|
| Our model (Elo) | 0.7143 | 0.4153 | 0.1350 | 0.984 | 0.974 | 0.790 | 0.458 | 0.096 |
| Market-anchored | 0.6887 | 0.3990 | 0.1279 | 0.934 | 0.924 | 0.768 | 0.451 | 0.095 |

## Kick-off betting backtest (our Elo model vs. Bet365 prices)

- Bets placed: 231 of 304 matches (edge above 5%)
- Return on investment: -14.5% (95% CI -40.6% to +16.7%)
- Closing-line value: -5.9% (95% CI -7.5% to -4.2%)
