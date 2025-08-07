import json
import pandas as pd

print("Testing data loading...")

# Test loading the JSON file
try:
    print("Loading JSON data...")
    with open('binance-trades-__20250804_234606_pretty.json', 'r') as f:
        data = json.load(f)
    
    print(f"Total hits: {data['hits']['total']['value']}")
    print(f"Actual hits returned: {len(data['hits']['hits'])}")
    
    # Count ETHUSDT records
    ethusdt_count = 0
    records = []
    
    for hit in data['hits']['hits']:
        source = hit['_source']
        if source.get('symbol') == 'ETHUSDT':
            ethusdt_count += 1
            price = source.get('price')
            quantity = source.get('quantity')
            timestamp = source.get('timestamp')
            
            if price is not None and quantity is not None and timestamp is not None:
                records.append({
                    'timestamp': timestamp,
                    'price': float(price),
                    'quantity': float(quantity),
                    'spread': float(source.get('spread', 0.01))
                })
    
    print(f"ETHUSDT records found: {ethusdt_count}")
    print(f"Valid ETHUSDT records: {len(records)}")
    
    if len(records) > 0:
        df = pd.DataFrame(records)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        print(f"Price range: {df['price'].min():.2f} - {df['price'].max():.2f}")
        print("First few records:")
        print(df.head())
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
