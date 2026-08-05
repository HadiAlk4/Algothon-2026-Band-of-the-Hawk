import numpy as np

nInst = 51
currentPos = np.zeros(nInst)

# Global memory: price where we last SOLD each instrument (buy must beat this)
last_sold_price = np.full(nInst, np.inf)

# Global memory: price where we last BOUGHT each instrument (needed for stop-loss)
entry_price = np.full(nInst, np.nan)

# Explicit "must sell before buying again" gate
can_buy = np.ones(nInst, dtype=bool)

# --- TUNABLE PARAMETERS ---
trade_budget = 9600      # base $ per buy order (before vol-scaling)
min_move_pct = 0.005     # require >=0.5% swing to count as a real low/high (kills noise trades)
sold_gap_pct = 0.005     # require price to be >=0.5% below last_sold_price to re-buy
stop_loss_pct = 0.05     # hard stop-loss: exit if price falls 5% below entry
vol_lookback = 20        # days used to estimate volatility for position sizing
vol_floor = 0.001        # floor on volatility so sizing doesn't explode for dead-flat stocks


def getMyPosition(prcSoFar):
    global currentPos, last_sold_price, entry_price, can_buy

    (nins, nt) = prcSoFar.shape

    # Need at least 3 days to spot a dip/peak
    if nt < 3:
        return np.zeros(nins)

    P_t2 = prcSoFar[:, -3]  # 2 days ago
    P_t1 = prcSoFar[:, -2]  # yesterday
    P_t  = prcSoFar[:, -1]  # today

    rpos = np.zeros(nins)

    # --- 1. IDENTIFY REAL LOWS/HIGHS (with minimum move size, not just 1-tick zigzags) ---
    is_low = (P_t1 < P_t2) & (P_t > P_t1) & ((P_t - P_t1) / P_t1 > min_move_pct)
    is_high = (P_t1 > P_t2) & (P_t < P_t1) & ((P_t1 - P_t) / P_t1 > min_move_pct)

    # --- 2. BUY RULE ---
    # 1) not currently holding (gated by can_buy, not just currentPos==0 — more robust)
    # 2) a genuine low just formed
    # 3) meaningfully lower than where we last sold
    in_cash = (currentPos == 0)
    lower_than_sold = (P_t < last_sold_price * (1 - sold_gap_pct))
    buy_signal = in_cash & is_low & lower_than_sold & can_buy

    # --- 3. SELL RULE ---
    holding_shares = (currentPos > 0)

    # Normal exit: a genuine high just formed
    high_exit = holding_shares & is_high

    # Stop-loss exit: price has fallen too far below our entry price
    with np.errstate(invalid="ignore"):
        stop_loss_hit = holding_shares & ~np.isnan(entry_price) & (
            P_t < entry_price * (1 - stop_loss_pct)
        )

    sell_signal = high_exit | stop_loss_hit

    # --- 4. VOLATILITY-BASED SIZING ---
    # Scale down budget for jumpy instruments so no single name dominates PL variance
    if nt > vol_lookback:
        window = prcSoFar[:, -(vol_lookback + 1):]
        rets = np.diff(window, axis=1) / window[:, :-1]
        vol = np.std(rets, axis=1)
    else:
        vol = np.full(nins, vol_floor)
    vol = np.maximum(vol, vol_floor)

    # Reference vol to normalize against (so budget ~= trade_budget for a "typical" stock)
    ref_vol = np.median(vol)
    size_scale = np.clip(ref_vol / vol, 0.25, 2.0)  # cap scaling so it's not extreme
    scaled_budget = trade_budget * size_scale

    # --- 5. EXECUTE ORDERS & UPDATE MEMORY ---
    rpos[buy_signal] = (scaled_budget[buy_signal] / P_t[buy_signal]).astype(int)
    rpos[sell_signal] = -currentPos[sell_signal]

    # Record exit price for stocks we just sold
    last_sold_price[sell_signal] = P_t[sell_signal]
    entry_price[sell_signal] = np.nan  # clear entry price once flat again

    # Record entry price for stocks we just bought
    entry_price[buy_signal] = P_t[buy_signal]

    # Update buy/sell gate
    can_buy[buy_signal] = False
    can_buy[sell_signal] = True

    currentPos = currentPos + rpos

    return currentPos