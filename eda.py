\
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

CLEAN = Path("data/clean")
ART = Path("artifacts")
ART.mkdir(exist_ok=True)

def profile(parquet_file: str, out_html: str):
    p = CLEAN / parquet_file
    if not p.exists():
        print(f"[eda] Skip: {parquet_file} not found")
        return
    
    df = pd.read_parquet(p)
    
    # Create a simple HTML report
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>{out_html.replace('.html', '')} - EDA Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            h1, h2 {{ color: #333; }}
            table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
            .summary {{ background-color: #f9f9f9; padding: 15px; margin: 10px 0; }}
        </style>
    </head>
    <body>
        <h1>Exploratory Data Analysis: {out_html.replace('.html', '')}</h1>
        
        <div class="summary">
            <h2>Dataset Summary</h2>
            <p><strong>Shape:</strong> {df.shape[0]} rows × {df.shape[1]} columns</p>
            <p><strong>Memory Usage:</strong> {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB</p>
        </div>
        
        <h2>Data Types</h2>
        {df.dtypes.to_frame('Data Type').to_html()}
        
        <h2>Missing Values</h2>
        {df.isnull().sum().to_frame('Missing Count').to_html()}
        
        <h2>Basic Statistics</h2>
        {df.describe().to_html()}
        
        <h2>First 5 Rows</h2>
        {df.head().to_html()}
        
        <h2>Last 5 Rows</h2>
        {df.tail().to_html()}
    </body>
    </html>
    """
    
    with open(ART / out_html, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"[eda] wrote artifacts/{out_html}")

if __name__ == "__main__":
    profile("matches.parquet", "eda_matches.html")
    profile("players_fc25.parquet", "eda_players.html")
