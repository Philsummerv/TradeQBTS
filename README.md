# TradeQBTS: strategy research and paper trading for D-Wave (QBTS)

A research setup for finding, checking and paper trading swing and day-trade
strategies on QBTS. The original Gemini spec and starter code are in
`docs/gemini_initial/`. Its two signals are implemented here as `gemini_mr` and
`gemini_breakout`, and they are tested against the other strategies under the same rules.

## Quick start

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m qbts fetch                         # QBTS + IONQ/RGTI/QUBT + QQQ/IWM/VIX + earnings + SEC filings
.venv\Scripts\python -m qbts dilution                      # how QBTS traded after each offering/shelf filing
.venv\Scripts\python -m qbts list                          # strategies and grid sizes
.venv\Scripts\python -m qbts backtest rsi2 --interval 1d -p entry_th=5 --trades
.venv\Scripts\python -m qbts sweep donchian --interval 1h  # in-sample sensitivity only
.venv\Scripts\python -m qbts walkforward gemini_breakout --interval 1h
.venv\Scripts\python -m qbts leaderboard --interval 1h     # all strategies -> reports/1h/
.venv\Scripts\python -m qbts paper gemini_breakout --interval 1h --best --broker sim
.venv\Scripts\python -m qbts dashboard                     # web UI -> http://127.0.0.1:8050
.venv\Scripts\python -m pytest -q
```

## Dashboard (`python -m qbts dashboard`)

A local web app (FastAPI and TradingView lightweight-charts) with four tabs:

- **Backtest replay:** choose a strategy, bar size, parameters (the latest walk-forward pick or the defaults) and costs. The backtest is computed on the server and then animated bar by bar. You see candles with entry and exit markers labelled with each trade's return, the working stop, earnings days, the equity curve vs buy & hold, live stats (return, max drawdown, win rate, current position) and the trade log. Controls: play/pause, speed from 5 to 1000 bars/s, and a slider to jump to any bar.
- **Walk-forward:** the run streams live. Each fold is added to the table and the out-of-sample equity curve as it finishes.
- **Leaderboard:** every strategy's walk-forward runs live with a progress bar. The equity lines grow fold by fold and the results table fills in as each strategy completes. When the run finishes it rewrites `reports/<interval>/` and `best_params.json`.
- **Paper journal:** the `paper_state/journal.csv` decisions, newest first.

Common flags: `--slippage-bps 10`, `--hold-earnings`, `--dilution-lockout 20`, `--dilution-exit`, `--cash 100000`, `--refresh`, `-p key=value`.
The sidebar has the same dilution controls, and the replay chart marks each filing's reaction session with a red **D**.

## Architecture

```
qbts/
  data.py        yfinance download -> parquet cache (merged, so intraday history grows each fetch)
                 build_dataset(): QBTS OHLCV + peer closes + VIX + days_to_earnings + days_since_dilution
                 fetch_filings(): every QBTS EDGAR filing -> data/filings_QBTS.csv
  features.py    causal indicators: RSI, ATR, Bollinger z/%B, RVOL (incl. time-of-day), OBV slope,
                 52w-low anchored VWAP, session VWAP, peer-basket residual
  strategies/    swing.py (1d/1h): buy_hold, gemini_mr, gemini_breakout, breakout_plus, rsi2,
                   bb_revert, donchian, ema_trend, peer_residual, short_offering
                 intraday.py (5m/15m/1h, flat every close): orb, vwap_revert, intraday_momentum
  engine.py      bar-by-bar single-asset engine (timing rules below)
  metrics.py     Sharpe/Sortino/DD/etc on daily returns, Deflated Sharpe, block-bootstrap CI
  research.py    sweep, walk-forward optimisation, leaderboard + reports/
  paper/         broker.py (SimBroker local JSON, AlpacaBroker paper REST) + runner.py
  dashboard/     FastAPI server + single-page UI (SSE streams for walk-forward progress)
  cli.py         python -m qbts ...
tests/           causality of every feature/strategy, fill and stop mechanics, runner
scripts/         paper_daily.ps1 (Task Scheduler, after close), paper_intraday.ps1 (loop)
```

### Rules that keep the backtest honest
- **No lookahead:** a signal is computed at a bar's close and filled at the next bar's open. Tests check that every feature and strategy gives the same output when future bars are removed.
- **Stops:** stops are checked against each bar's high and low. If the price gaps through a stop, the fill is at the open, not the stop price. If a stop and a target are both hit in the same bar, the stop counts.
- **Costs:** 10 bps slippage per side by default, plus a 2x cost column in every leaderboard. Shorts pay a 15% annual borrow fee.
- **Earnings:** positions are closed at the close of the session before each report, and no new entries are opened into it. `--hold-earnings` turns this off. Buy & hold always holds through earnings.
- **Data:** only data from the 2022-08-08 listing onward is used. Rows before that are SPAC-shell prices.
- **Dilution filings:** a filing counts from its EDGAR acceptance time, the moment it became public. A bar only "knows" filings accepted before its close, and the earliest exit is the next bar's open. Most QBTS offerings are filed between 20:00 and 22:00 ET, so that exit is the gap open.
- **Parameter choice:** parameters are picked only by walk-forward, never by the full-sample sweep. Parameters chosen on window N are traded unseen on window N+1, and the out-of-sample (OOS) windows are joined into one equity curve.
- **Overfitting checks:** Deflated Sharpe (adjusted for the number of strategies compared), a 90% bootstrap CI on Sharpe, the median Sharpe across the whole grid, and how often folds pick the same parameters.
- **Paper = backtest:** the live runner replays the same engine over recent bars and trades towards its final state. Paper trading therefore can't drift from the tested logic. By default it only enters on a fresh signal and never joins a trade late.

## Research plan

| Phase | Goal | Status |
|---|---|---|
| 1. Infrastructure | data cache, engine, strategy library, walk-forward, reports, paper runner, tests | done |
| 2. Baseline sweep | walk-forward leaderboard on 1d / 1h / 15m / 5m | done (results below) |
| 3. Shortlist | ≥ 0.5 OOS Sharpe after 2x costs, CI not far below 0, broad grid support, sensible DD | in progress |
| 4. Forward test | 4-8 weeks of paper trading for the shortlist; compare journal vs backtest expectation | next |
| 5. Refine | regime filter and vol-target sizing (round 2, done), SEC dilution lockout (round 3, done), short-after-offering, ensembles | in progress |
| 6. Intraday data | keep running `fetch` weekly (5m history only goes back 60 days); optionally add Alpaca/Polygon bars for years of minute data | ongoing |

## First results (data through 2026-10-16)

Full tables are in `reports/<interval>/leaderboard.md`, with equity charts, fold choices and trade lists alongside.

**1h bars (OOS 2024-08 → 2026-10, about 2.2 years)**

| strategy | OOS Sharpe | 90% CI | CAGR | max DD | trades | Sharpe @2x cost |
|---|---|---|---|---|---|---|
| buy_hold | 1.57 | 0.37 – 2.63 | 269% | −77% | – | 1.56 |
| ema_trend | 1.22 | −0.08 – 2.34 | 126% | −68% | 72 | 1.15 |
| **gemini_breakout** | **1.17** | **0.22 – 2.02** | **74%** | **−39%** | 45 | 1.11 |
| donchian | 0.97 | −0.06 – 1.92 | 65% | −57% | 61 | 0.92 |
| orb (day trade) | 0.84 | −0.37 – 1.96 | 30% | −27% | 109 | 0.57 |
| rsi2 / bb_revert / peer_residual / vwap_revert / gemini_mr | ≤ 0.2 | | | | | |

**1d bars (OOS 2023-08 → 2026-10):** buy_hold 1.04 (−72% DD), peer_residual 1.01 (−32% DD, 22 trades),
rsi2 0.89 (−46% DD); the trend and breakout strategies were weak on daily bars. `gemini_mr` never traded:
its conditions almost never all line up at once.

**5m/15m:** there are only about 30 OOS sessions, which is far too few to conclude anything. ORB was the only strategy with a positive Sharpe.

### Round 2: `breakout_plus` (2026-10-17)
This is `gemini_breakout` with three optional filters, each chosen per fold by walk-forward. The **regime** filter requires the trend to be up: QBTS, the peer basket, or QQQ above its 100-bar SMA. **Peer confirmation** requires IONQ/RGTI to be up over the last 5 bars. **Vol-target sizing** scales each position down when volatility is high.

| 1h, OOS 2024-08 → 2026-10 | OOS Sharpe | 90% CI | CAGR | max DD | Sharpe @2x cost | grid median |
|---|---|---|---|---|---|---|
| **breakout_plus** | **1.65** | **0.68 – 2.53** | 118% | **−35%** | 1.59 | 1.07 |
| buy_hold | 1.57 | 0.37 – 2.63 | 269% | −77% | 1.56 | – |
| gemini_breakout | 1.17 | 0.22 – 2.02 | 74% | −39% | 1.11 | 0.87 |

- In 9 of 13 folds, walk-forward picked the **QBTS-above-its-100-bar-SMA** filter. Only taking breakouts in an uptrend is the improvement that carries the result.
- `breakout_plus` is in the market only about 8% of the time, so most of the time the capital is free.
- On daily bars it trades too rarely (7 OOS trades) to judge.
- Caveat: I designed this variant *after* seeing round 1, on the same history, so its OOS Sharpe is somewhat optimistic. DSR is 0.55, still not significant. Forward paper trading is the real test.

### Round 3: SEC dilution lockout (2026-10-17)
`python -m qbts dilution` pulls every D-Wave EDGAR filing. It counts 13 dilution events since listing: ATM/offering 424B5s, selling-holder 424B7s, and new S-3/S-1 shelves. The 107 resale 424B3 supplements are excluded because QBTS files one with nearly every 8-K. How QBTS traded around those 13 events (`reports/dilution_event_study.md`):

| window | after a filing | an average day |
|---|---|---|
| reaction day (prev close → close) | −6.7% (down 10 of 13) | +0.4% |
| next 20 sessions | −13.0% (down 11 of 13) | +12.5% |
| next 20 sessions minus IONQ/RGTI | −14.4% | +2.3% |

Two engine options act on this. `--dilution-exit` sells longs at the first open after a filing. `--dilution-lockout N` blocks new longs for N sessions. The walk-forward OOS Sharpe for four settings fixed in advance (`reports/dilution_compare.csv`):

| strategy | off | exit | exit + lock 10 | exit + lock 20 |
|---|---|---|---|---|
| buy_hold 1h | 1.57 (DD −77%) | 1.61 | 1.72 | **1.78 (DD −66%)** |
| donchian 1h | 0.97 (DD −57%) | 1.24 | 1.13 | **1.51 (DD −37%)** |
| ema_trend 1h | 1.22 | 1.24 | 1.17 | 1.31 |
| breakout_plus 1h | **1.65** | 1.60 | 1.10 | 1.07 |
| gemini_breakout 1h | **1.17** | 1.13 | 0.87 | 0.88 |
| buy_hold 1d | 1.04 | 1.04 | 1.25 | **1.33** |
| peer_residual 1d | 1.01 | 0.95 | 1.04 | **1.24** |

- **The lockout helps strategies that hold through dilution:** buy & hold, channel trend, and daily peer reversion. Stepping aside for about a month after an offering removes much of the post-ATM bleed.
- **It hurts the short-hold breakout strategies.** Almost all of that cost is the December 2024 ATM: QBTS kept ripping while D-Wave sold stock, and the lockout blocked two +30% target hits. ATMs get sold into strength, so a fast breakout trade with a stop can still profit from the squeeze.
- **So the lockout is off by default and is a per-strategy setting.** Use `exit + lock 20` for donchian / buy_hold / peer_residual, and leave breakout_plus without it. With 13 events and four settings tried, treat these numbers as a hint, not proof.

### Round 4: `short_offering` (2026-10-17)
This strategy shorts QBTS at the first open after an offering or shelf filing becomes public, then covers after `hold_days` sessions or at a buy-stop `stop_pct` above the previous close. It shorts 50% of equity. It is the first strategy to use the engine's `open_target` column, an order executed at a bar's open that may only use information public before that open. A test enforces this by changing the traded bar's prices and checking that the decision doesn't change. The paper runner queues the order for the next open: run it pre-market, at 09:20 ET.

| | trades | Sharpe | max DD |
|---|---|---|---|
| fixed defaults (hold 10, stop 25%), full history, 1d (in-sample) | 12 | 0.60 | −38% |
| walk-forward OOS, 1d (2023-08 →) | 6 | 0.26 (CI −0.69 – 0.92) | −25% |
| walk-forward OOS, 1h (2024-08 →) | 6 | −0.68 (CI −1.45 – 0.57) | −45% |

- **It does not pass walk-forward.** The training windows keep choosing the tight 15% stop. Then the December 2024–January 2025 quantum mania arrives, with offerings filed into a vertical rally, and three shorts in a row get stopped out or gapped through. One of them lost 50% on a gap up.
- 8 of the 12 full-history trades are winners, but there are only around 6 OOS events. That isn't enough to separate an edge from luck either way. The 2× cost and 50% borrow stress tests change little; the risk is the squeezes, not the costs.
- **Status:** not on the shortlist. It can be paper traded as a small sleeve with the fixed defaults to collect forward events, without trusting the backtest. The `below_sma` regime would have skipped the mania shorts, but it leaves only 4 trades in 4 years, and choosing it now would be fitting to that one episode.

### What this means so far
1. **No strategy has a statistically proven edge yet.** All Deflated Sharpe values are below 0.95, and most confidence intervals include zero. Buy & hold did best on raw return because of QBTS's 2024-25 rally of roughly 30x.
2. **On 1h bars, the momentum and breakout strategies look the most promising.** `gemini_breakout` kept most of its OOS Sharpe with about half of buy & hold's drawdown. Its equity curve kept rising through 2025-26 while buy & hold fell more than 70% from its peak. It held up at 2x costs, and its grid median Sharpe (0.87) shows it isn't one lucky parameter set. **This is the top candidate for paper trading.**
3. **Short-term mean reversion did not work on 1h bars** (rsi2, bb_revert, vwap_revert). That fits how QBTS trades: it moves on news and its momentum persists.
4. **The fixed-price ideas in the Gemini spec ($11.35 floor, $11.10 stop) can't be backtested** and go stale fast. They were replaced with rolling levels.
5. **Suggested paper-trade shortlist:** `breakout_plus` 1h (main, see round 2), `gemini_breakout` 1h (control), `peer_residual` 1d (uncorrelated swing), and `orb` 5m (day trade, while intraday history builds up).

## Paper trading

### Current shortlist (`paper_shortlist.json`)
| account | strategy | bars | rules |
|---|---|---|---|
| `breakout_plus_1h` | breakout_plus | 1h | latest walk-forward params, no dilution rule |
| `donchian_1h_dilution` | donchian | 1h | entry 10 / exit 5 / 2×ATR trail, plus dilution exit and a 20-session lockout |

```powershell
.venv\Scripts\python -m qbts paper-shortlist                       # one decision for each strategy now
.venv\Scripts\python -m qbts paper-shortlist --loop --until 16:05  # every 1h bar (plus 09:20 pre-open) until the close
powershell -ExecutionPolicy Bypass -File scriptsegister_paper_task.ps1   # one-time: run it every weekday at 09:15
```
Each strategy has its own sim account (`paper_state/sim_<name>_account.json`) so the two never fight over one QBTS position. Decisions go to `paper_state/journal.csv` (the dashboard's Paper journal tab), and each day's log goes to `paper_state/shortlist_<date>.log`. The Alpaca adapter is refused for the shortlist, because one Alpaca paper account holds one net QBTS position. Use one Alpaca paper account per strategy if you move to it.

To watch a recent window in the dashboard, set **Replay from** (or click 3M / 6M / 1Y). The backtest still runs on all history, so indicators are warmed up and open positions carry in; equity and stats restart at 1.0 on that date. `reports/paper_shortlist_last6m.png` is that replay for the shortlist over Apr–Oct 2026: QBTS −45%, breakout_plus +32% (max DD −4%), donchian + dilution rules +46% (max DD −18%). Those parameters were chosen with data that includes this window, so treat it as a demonstration, not out-of-sample evidence.

- **SimBroker** (default): a local JSON account in `paper_state/`, filled at the last close plus slippage. It's for testing the plumbing.
- **SEC filings:** EDGAR requires a contact in the User-Agent. Set `SEC_USER_AGENT="TradeQBTS you@example.com"` in `.env`. Without it, the existing `data/filings_QBTS.csv` is reused and the lockout sees no new filings. When dilution options are on, the paper runner also checks for filings accepted after the last bar, so an offering filed at 20:30 is sold at the next open.
- **Alpaca paper** (a real simulated market, free): copy `.env.example` to `.env`, add your paper keys, then use `--broker alpaca`. The adapter refuses to use any endpoint that isn't paper. Entries are sent with a one-triggers-other (OTO) protective stop.
- **Daily or 1h bars:** schedule `scripts\paper_daily.ps1 -Strategy gemini_breakout -Interval 1h` to run each bar, or once after 16:05 ET for 1d. For intraday loops, use `scripts\paper_intraday.ps1 -Strategy orb -Interval 5m`.
- Every decision is logged to `paper_state/journal.csv`. Compare it with the backtest's trade list for the same dates. If live fills drift from the model, the cost assumptions are wrong.

## Known limitations
- yfinance data is free and unofficial. Intraday history is short, and 1h bars start at :30.
- The peer-residual strategy uses only IONQ and RGTI. The sympathy relationships may change.
- There is no news feed. SEC filings cover registered offerings only: a deal announced by press release before its 424B is filed is caught late, and private placements filed only on 8-K are missed.
- Each walk-forward fold starts flat, and any open position is marked at the fold's end.
- This is research software for paper trading, not financial advice.
