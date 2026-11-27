import requests
import json

STARTING_CAPITAL = 10.0  
FEE_RATE = 0.00055       

L2_DROP = 0.010          
L3_DROP = 0.020          
TP_PCT  = 0.030          
SL_PCT  = 0.020          

def fetch_bybit_candles(limit=1000, timeframe="240"):
    print(f"\nFetching {limit} candles of XAUUSDT from Bybit ({timeframe})...")
    # We use api.bytick.com (Bybit's backup domain for cloud servers)
    url = "https://api.bytick.com/v5/market/kline"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json"
    }
    params = {"category": "linear", "symbol": "XAUUSDT", "interval": timeframe, "limit": limit}
    
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        
        # If it fails, print the raw HTML/text so we can see why
        try:
            data = resp.json()
        except json.JSONDecodeError:
            print(f"BYBIT BLOCKED US. Raw response: {resp.text[:200]}...")
            return []
            
        if data.get("retCode") != 0:
            print("Bybit API Error:", data.get('retMsg'))
            return []
            
        raw = data["result"]["list"]
        candles = []
        for row in reversed(raw):
            candles.append({
                "t": int(row[0]), "o": float(row[1]), "h": float(row[2]),
                "l": float(row[3]), "c": float(row[4]), "v": float(row[5]),
            })
        return candles
    except Exception as e:
        print(f"NETWORK ERROR: {e}")
        return []

def compute_sma(candles, n):
    if len(candles) < n: return None
    return sum(c["c"] for c in candles[-n:]) / n

def find_zones(candles):
    zones = []
    for i in range(3, len(candles) - 3):
        window = candles[i-3:i+4]
        if candles[i]['l'] == min(c['l'] for c in window):
            zones.append({"type": "support", "price": candles[i]['l']})
        if candles[i]['h'] == max(c['h'] for c in window):
            zones.append({"type": "resistance", "price": candles[i]['h']})
            
    strong_zones = []
    for z in zones:
        found = False
        for sz in strong_zones:
            if sz['type'] == z['type'] and abs(sz['price'] - z['price']) / sz['price'] <= 0.005:
                sz['touches'] += 1
                found = True
                break
        if not found:
            strong_zones.append({"type": z['type'], "price": z['price'], "touches": 1})
            
    return [z for z in strong_zones if z['touches'] >= 2]

def run_simulation(candles, zones, timeframe):
    capital = STARTING_CAPITAL
    in_trade = False
    direction = None
    total_invested = 0
    position_size_qty = 0
    layers_filled = 0
    first_entry_price = 0

    for i in range(50, len(candles) - 1):
        candle = candles[i]
        sma = compute_sma(candles[:i+1], 50) 
        
        if not in_trade:
            for zone in zones:
                if candle['c'] > sma and zone['type'] == "support":
                    if candle['l'] <= zone['price'] * 1.002 and candle['c'] > zone['price']:
                        in_trade = True; direction = "LONG"
                        first_entry_price = zone['price']; layers_filled = 1
                        usdt = (capital * 1.0) * 0.10 
                        total_invested += usdt; position_size_qty += usdt / first_entry_price
                        break
                elif candle['c'] < sma and zone['type'] == "resistance":
                    if candle['h'] >= zone['price'] * 0.998 and candle['c'] < zone['price']:
                        in_trade = True; direction = "SHORT"
                        first_entry_price = zone['price']; layers_filled = 1
                        usdt = (capital * 1.0) * 0.10 
                        total_invested += usdt; position_size_qty += usdt / first_entry_price
                        break
                        
        if in_trade:
            avg_entry = total_invested / position_size_qty if position_size_qty > 0 else first_entry_price
            
            if direction == "LONG":
                if layers_filled == 1 and candle['l'] <= first_entry_price * (1 - L2_DROP):
                    layers_filled = 2; usdt = (capital * 1.0) * 0.30 
                    total_invested += usdt; position_size_qty += usdt / candle['c']
                elif layers_filled == 2 and candle['l'] <= first_entry_price * (1 - L3_DROP):
                    layers_filled = 3; usdt = (capital * 1.0) * 0.60 
                    total_invested += usdt; position_size_qty += usdt / candle['c']
                    
                avg_entry = total_invested / position_size_qty
                if candle['h'] >= avg_entry * (1 + TP_PCT):
                    gross = position_size_qty * (avg_entry * (1 + TP_PCT)) - total_invested
                    capital += (gross - (total_invested * FEE_RATE * 2))
                    in_trade = False; total_invested = 0; position_size_qty = 0
                elif candle['c'] < first_entry_price * (1 - L3_DROP - SL_PCT):
                    loss = total_invested - (position_size_qty * candle['c'])
                    capital -= (loss + (total_invested * FEE_RATE * 2))
                    in_trade = False; total_invested = 0; position_size_qty = 0
                    
            elif direction == "SHORT":
                if layers_filled == 1 and candle['h'] >= first_entry_price * (1 + L2_DROP):
                    layers_filled = 2; usdt = (capital * 1.0) * 0.30 
                    total_invested += usdt; position_size_qty += usdt / candle['c']
                elif layers_filled == 2 and candle['h'] >= first_entry_price * (1 + L3_DROP):
                    layers_filled = 3; usdt = (capital * 1.0) * 0.60 
                    total_invested += usdt; position_size_qty += usdt / candle['c']
                    
                avg_entry = total_invested / position_size_qty
                if candle['l'] <= avg_entry * (1 - TP_PCT):
                    gross = total_invested - (position_size_qty * (avg_entry * (1 - TP_PCT)))
                    capital += (gross - (total_invested * FEE_RATE * 2))
                    in_trade = False; total_invested = 0; position_size_qty = 0
                elif candle['c'] > first_entry_price * (1 + L3_DROP + SL_PCT):
                    loss = (position_size_qty * candle['c']) - total_invested
                    capital -= (loss + (total_invested * FEE_RATE * 2))
                    in_trade = False; total_invested = 0; position_size_qty = 0

    profit_pct = ((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100
    print(f"\n=== {timeframe} GOLD (LONG + SHORT) ===")
    print(f"Net Profit: {profit_pct:.2f}% (${capital:.2f})")

if __name__ == "__main__":
    c4h = fetch_bybit_candles(1000, "240")
    if c4h:
        z4h = find_zones(c4h)
        run_simulation(c4h, z4h, "4-Hour")

    c1h = fetch_bybit_candles(1000, "60")
    if c1h:
        z1h = find_zones(c1h)
        run_simulation(c1h, z1h, "1-Hour")
