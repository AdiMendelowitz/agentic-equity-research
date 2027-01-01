# Looks behind the model's charts

Every look taken at the data while `panel-v1` was designed, before the digest was posted on [issue 57](https://github.com/AdiMendelowitz/agentic-equity-research/issues/57). "Charted" marks a look that was drawn at some point, and not every drawing was published. With this many looks some patterns appear by chance, so none of them supports a claim. The looks at the published result files are on the [evaluation page](../evaluation.md#exploratory-looks).

## Frozen 2026 prices and recorded predictions

These used only days up to 3 November 2026, the development sample. No outcome of the later block was opened.

1. Coverage of the price file: 52 tickers, 1 May to 11 December, adjusted closes only.
2. Up-rate by month and by ticker.
3. Share of names up by start date, against independent names (charted).
4. Mean pairwise correlation; the GOOG and GOOGL pair.
5. Annualised volatility by name; days beyond 15%; unchanged closes; first-order autocorrelation.
6. Eight signals against the next five-session return, across names: 1, 5, 10 and 21-session return, 20-session volatility, largest daily rise, distance from the 40-session high, price level (seven charted).
7. The same eight by month (charted).
8. The same eight in rising and falling markets.
9. The same eight in calm and volatile markets.
10. Price level against the next return within each name, real and shuffled (charted).
11. Five-session return against the next return within each name.
12. Drift of price levels and of returns between the first 88 sessions and the rest.
13. Distribution of the 139 raw model probabilities.
14. Raw probability against the outcome, 125 resolved rows, by band, with names and dates per band (charted).
15. Excess log loss of the raw probability over a constant, resampled by name.

## Synthetic data, seeds 6000 to 6007

16. Training and test loss by model, rows per ticker and tickers pooled (charted).
17. Loss by number of trees, per ticker and pooled (charted).
18. Class reweighting on and off, balanced and rising markets.
19. Apparent strength and drift of 75 features, with and without a signal (charted).
20. Correlation groups among the 37 columns (charted).
21. Pooled recipes: feature sets, regularisation, small trees, averages, partial pooling, in four settings (charted in part).
22. Released blend and per-ticker repairs on the same data (charted in part). Complete for the 0.3-everywhere setting only; the run was stopped after two rising-market universes, and those are not used.
23. Loss in calm and volatile states (charted), rising and falling markets, and by age of the fit.
24. Spread of the planned contrasts between universes, for sizing.

## Real prices, 2015 to 2022

39 names had enough rows. The file of prices from 2023 to April 2026 was not opened.

25. Data health: gaps, zero volume, bad highs and lows, large moves, listing dates.
26. Thirty-six features against the next five-session return, across names, whole period and by year (five charted).
27. The same thirty-six in calm, volatile, rising and falling markets.
28. Up-rate by year; share of names up by day against independent names.
29. Price level against the next return within names, 640-session windows.
30. Intervals for reversal and volatility signals by market state, and by fifths of volatility (charted).
31. Apparent strength and drift of the features, real order and shuffled days (charted). The scale-free set of this look still held the released column `CCI_20_0.015`, before `panel-v1` computed the index itself.
32. Duplicate columns on real prices (about 20 groups).
33. Walk-forward comparison, 19 refits, mid-2018 to 2022: released blend, two baselines, 18 pooled arms (three charted), by year and by volatility, and calibration of the released blend (charted).

## Rehearsals of the finished code

34. The real-price step, run twice on 2018 to 2022 prices to check the code and its power. Both runs gave the same numbers, which the [design](design.md) quotes in section 5.
35. The synthetic part, run on seeds 6500 to 6503 to check the code and its running time.
