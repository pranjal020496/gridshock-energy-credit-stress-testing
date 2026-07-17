# Methodology

GridShock is structured as a compact consulting case rather than a prediction competition.

1. Generate a monthly electricity-market and macroeconomic history.
2. Compare a seasonal-naive forecast with a SARIMAX model.
3. Build a borrower portfolio with sector-specific energy intensity, pricing power and financial resilience.
4. Translate scenario paths into revenue, energy-cost, interest-cost, EBITDA and debt-service changes.
5. Adjust borrower probabilities of default with a transparent log-odds stress function.
6. Simulate defaults and losses using correlated Monte Carlo risk-factor paths.
7. Report expected loss, tail loss, covenant breaches and sector contributions.

The main limitation is that the portfolio and macroeconomic history are synthetic. The project demonstrates the analytical workflow and software design, not a production capital model.
