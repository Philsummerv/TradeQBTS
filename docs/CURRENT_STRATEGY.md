# Current paper-trading strategy (QBTS)

*As of 2026-10-17. Source of truth for parameters: `paper_shortlist.json`.
Code: `qbts/strategies/swing.py`. Research history and full tables: `README.md`.*

Two independent long-only strategies trade D-Wave (QBTS) on **1-hour bars**, each in
its own simulated $100,000 account. Both are trend/momentum systems: QBTS moves on news
and its moves tend to persist, which is why short-term mean reversion failed in testing.

| | breakout_plus (main) | donchian + dilution rules (second) |
|---|---|---|
| Idea | Buy a volume-confirmed breakout, only in an uptrend | Buy a new 10-hour high, step aside around share offerings |
| Typical hold | ~8 hours (about 1–2 sessions) | ~10 hours |
| Time in market | ~8% | ~20% |
| Trades per year | ~19 | ~34 |
| Win rate | ~46–57% | ~35–41% (many small stop-outs, a few big winners) |

---

## 1. breakout_plus

### Entry (all must be true at the close of an hourly bar; buy at the next bar's open)
1. **Above short-term trend:** close > 10-bar simple moving average.
2. **Above the "since-the-low" VWAP:** close > the VWAP anchored at the lowest low of
   the last 252 bars (roughly the last 36 sessions). Buyers since the low are in profit.
3. **Volume surge:** this bar's volume ≥ **3.0×** the average of the previous 20 bars.
4. **Accumulation:** the 10-bar slope of on-balance volume is positive.
5. **Calm market:** the previous day's VIX close is not above 22.
6. **Uptrend regime:** QBTS close > its **100-bar** moving average (about 14 sessions).
   This filter is the main improvement over the original Gemini breakout.

### Position size
Vol-targeted: shares = equity × min(1, 0.80 ÷ realised volatility), where realised
volatility is the annualised volatility of the last 20 hourly returns, clamped to
10–100% of equity. In practice QBTS is volatile enough that most positions are a fraction of equity.

### Exit (whichever comes first)
- **Trend break:** close below the 10-bar moving average → sell at the next open.
- **Trailing stop:** starts at, and ratchets up to, close − **2.5 × ATR(14)** at each bar
  close. It never moves down. Checked against every bar's low; a gap below it fills at the open.
- **Take profit:** +30% from entry.
- **Earnings:** flat at the close of the session before each earnings report, and no
  new entries into it.

### Dilution rule
None. Testing showed that a post-offering lockout *hurt* this strategy: D-Wave sells ATM
stock into strength, and the breakouts during the December 2024 ATM were big winners.

### Evidence (walk-forward, out-of-sample Aug 2024 → Oct 2026)
Sharpe **1.65** (90% CI 0.68–2.53), CAGR 118%, max drawdown **−35%** (buy & hold: −77%),
44 trades, profit factor 2.6. Sharpe at 2× trading costs: 1.59. Median Sharpe across all
128 parameter combinations: 1.07, so it isn't one lucky setting.
**Caveats:** this variant was designed after seeing the round-1 results, so the OOS number is
somewhat optimistic. Deflated Sharpe is 0.55, below the 0.95 significance bar.

---

## 2. donchian + dilution rules

### Entry (at the close of an hourly bar; buy at the next bar's open)
- Close > the highest high of the **previous 10 bars** (a fresh ~1.5-session high).
- No SEC dilution filing in the last **20 sessions** (see below).

### Position size
100% of equity.

### Exit (whichever comes first)
- **Channel exit:** close < the lowest low of the previous **5 bars** → sell at the next open.
- **Trailing stop:** close − **2.0 × ATR(14)**, ratcheting up only.
- **Dilution filing:** if an offering/shelf filing becomes public while holding, sell at the
  first open after it (usually the next morning, since D-Wave files around 20:30 ET).
- **Earnings:** same as above.

### What counts as a dilution filing
Pulled from SEC EDGAR, timed by the filing's acceptance timestamp:
424B1/2/4/5/7 prospectuses (ATM programs, priced deals, selling stockholders),
S-3 / S-3ASR / S-1 / F-3 shelf registrations, and S-3MEF/S-1MEF.
**Not counted:** 424B3 resale supplements. D-Wave staples one to nearly every 8-K, so they are noise.
Since listing, QBTS fell on average **−6.7%** on the reaction day and **−13%** over the
next 20 sessions (vs +12.5% for an average 20-session window), across 13 events.

### Evidence (walk-forward, out-of-sample Aug 2024 → Oct 2026)
With the dilution rules: Sharpe **1.51** (90% CI 0.61–2.30), max drawdown **−37%**, 54 trades.
Without them: Sharpe 0.97, drawdown −57%.
**Caveats:** the dilution rules were picked from four pre-set variants after an event
study on the same history, which is only 13 events. Parameter stability is low: walk-forward
picked these exact settings in only ~23% of folds.

---

## How the paper trading runs
- **Schedule:** Windows task "TradeQBTS paper shortlist", weekdays 09:15 ET. It fetches data,
  then decides at 09:20 (pre-open) and ~30 s after every hourly bar closes
  (10:30 … 15:30 and the 16:00 close), then exits at 16:05.
- **Keeping the PC up:** the task wakes the PC at 09:15 (usually only works when plugged in), and the
  script blocks idle sleep until 16:05. Closing the lid still sleeps it. Downloads retry after a wake,
  and Python is restarted every 2 minutes if it crashes (e.g. Smart App Control blocking a DLL).
- **Same logic as the backtest:** each decision re-runs the backtest engine over recent history
  and moves the account to the engine's state. It only enters on a *fresh* signal; it never
  joins a trade late. Exits are always honoured.
- **Fills (sim):** last close ± 10 bps slippage. Stops are checked against each bar's high/low.
- **Records:** `paper_state/journal.csv` (dashboard → Paper journal),
  `paper_state/sim_<name>_account.json`, `paper_state/shortlist_<date>.log`.

## What to expect, and when to worry
- **Most days nothing happens.** breakout_plus is out of the market ~92% of the time.
- **Losing streaks are normal for donchian:** about 60% of its trades lose, mostly small
  stop-outs. The edge comes from occasional large trend moves.
- **Review after 4–8 weeks** (or ~10 trades per strategy). Compare each journal trade with
  the dashboard replay for the same dates. They should match; if fills drift, the cost
  assumptions are wrong.
- **Stop or re-research a strategy if:** its paper drawdown exceeds its backtest worst
  (−35% / −37%); it trades very differently from the replay (a logic or data bug); or
  after ~20 trades its profit factor is below 1.

## Known risks the model does not cover
- News and press-release offerings before the 424B is filed, and private placements disclosed only on 8-K.
- Halts and extreme gaps; the stop only fills at the next available price.
- yfinance data is unofficial, and 1h bars start at :30.

*Research software for paper trading, not financial advice.*
