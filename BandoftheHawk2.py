import numpy as np

nInst = 51
currentPos = np.zeros(nInst)

# Global memory bank to track where you sold each instrument
# Starts at infinity so the VERY FIRST low is always accepted!
last_sold_price = np.full(nInst, np.inf)

def getMyPosition(prcSoFar):
    global currentPos, last_sold_price
    (nins, nt) = prcSoFar.shape
    
    # We need at least 4 days to identify a 2-day dip (low) or a peak (high)
    if nt < 4:
        return np.zeros(nins)
    
    P_t3 = prcSoFar[:, -4]  # 3 days ago
    P_t2 = prcSoFar[:, -3]  # 2 days ago
    P_t1 = prcSoFar[:, -2]  # Yesterday
    P_t  = prcSoFar[:, -1]  # Today
    
    trade_budget = 9600  # Spend $9,600 per buy order
    rpos = np.zeros(nins)
    
    # --- 1. IDENTIFY LITERALLY THE FIRST LOW AND FIRST HIGH ---
    # A "Low" forms when price was falling for 2 days and just bounced up today (trough at P_t1)
    is_low = (P_t2 < P_t3) & (P_t1 < P_t2) & (P_t > P_t1)
    
    # A "High" forms when price was rising and just dipped today (peak at P_t1)
    is_high = (P_t1 > P_t2) & (P_t < P_t1)
    
    # --- 2. LONG TERM TREND FILTER (250 Days) ---
    # Buy only if the current price is significantly below its 250-day moving average
    long_term_buy = np.ones(nins, dtype=bool)
    if nt >= 250:
        sma = np.mean(prcSoFar[:, -250:], axis=1)
        std = np.std(prcSoFar[:, -250:], axis=1)
        # Calculate Z-score to measure how far we are below the mean
        z = (P_t - sma) / (std + 1e-8)
        # Require price to be at least 1.1 standard deviations below the 250-day average
        long_term_buy = (z < -1.1)
    
    # --- 3. BUY RULE (Only when we are in cash: currentPos == 0) ---
    # Buy if:
    # 1) We don't own shares right now (currentPos == 0)
    # 2) Literally a 2-day low just formed (is_low)
    # 3) Today's price is LOWER than where we last sold (P_t < last_sold_price)
    # 4) The stock is in a long-term dip (long_term_buy)
    in_cash = (currentPos == 0)
    lower_than_sold = (P_t < last_sold_price)
    buy_signal = in_cash & is_low & lower_than_sold & long_term_buy
    
    # --- 4. SELL RULE (Only when we are holding shares: currentPos > 0) ---
    # Sell if:
    # 1) We currently own shares (currentPos > 0)
    # 2) Literally a high just formed (is_high)
    holding_shares = (currentPos > 0)
    sell_signal = holding_shares & is_high
    
    # --- 5. EXECUTE ORDERS & UPDATE MEMORY ---
    # Execute Buys
    rpos[buy_signal] = (trade_budget / P_t[buy_signal]).astype(int)
    
    # Execute Sells: Sell 100% of the shares we are currently holding to go back to cash!
    rpos[sell_signal] = -currentPos[sell_signal]
    
    # Record the exit price for stocks we just sold today!
    last_sold_price[sell_signal] = P_t[sell_signal]
    
    # Update our global holding ledger
    currentPos = currentPos + rpos
    return currentPos
 