import numpy as np

nInst = 51
currentPos = np.zeros(nInst)

# Global memory bank to track where you sold each instrument
# Starts at infinity so the VERY FIRST low is always accepted!
last_sold_price = np.full(nInst, np.inf)

def getMyPosition(prcSoFar):
    global currentPos, last_sold_price
    (nins, nt) = prcSoFar.shape
    
    # We need at least 3 days to identify a dip (low) or a peak (high)
    if nt < 3:
        return np.zeros(nins)
    
    P_t2 = prcSoFar[:, -3]  # 2 days ago
    P_t1 = prcSoFar[:, -2]  # Yesterday
    P_t  = prcSoFar[:, -1]  # Today
    
    trade_budget = 9600  # Spend $9,600 per buy order
    rpos = np.zeros(nins)
    
    # --- 1. IDENTIFY LITERALLY THE FIRST LOW AND FIRST HIGH ---
    # A "Low" forms when price was falling and just bounced up today (trough at P_t1)
    is_low = (P_t1 < P_t2) & (P_t > P_t1)
    
    # A "High" forms when price was rising and just dipped today (peak at P_t1)
    is_high = (P_t1 > P_t2) & (P_t < P_t1)
    
    # --- 2. BUY RULE (Only when we are in cash: currentPos == 0) ---
    # Buy if:
    # 1) We don't own shares right now (currentPos == 0)
    # 2) Literally a low just formed (is_low)
    # 3) Today's price is LOWER than where we last sold (P_t < last_sold_price)
    in_cash = (currentPos == 0)
    lower_than_sold = (P_t < last_sold_price)
    buy_signal = in_cash & is_low & lower_than_sold
    
    # --- 3. SELL RULE (Only when we are holding shares: currentPos > 0) ---
    # Sell if:
    # 1) We currently own shares (currentPos > 0)
    # 2) Literally a high just formed (is_high)
    holding_shares = (currentPos > 0)
    sell_signal = holding_shares & is_high
    
    # --- 4. EXECUTE ORDERS & UPDATE MEMORY ---
    # Execute Buys
    rpos[buy_signal] = (trade_budget / P_t[buy_signal]).astype(int)
    
    # Execute Sells: Sell 100% of the shares we are currently holding to go back to cash!
    rpos[sell_signal] = -currentPos[sell_signal]
    
    # Record the exit price for stocks we just sold today!
    last_sold_price[sell_signal] = P_t[sell_signal]
    
    # Update our global holding ledger
    currentPos = currentPos + rpos
    return currentPos