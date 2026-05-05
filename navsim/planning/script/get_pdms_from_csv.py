import pandas as pd
import numpy as np
import argparse
from pathlib import Path

def calculate_pdms_score(row):
    nc = row['no_at_fault_collisions']
    dac = row['drivable_area_compliance']
    ttc = row['time_to_collision_within_bound']
    c = row['history_comfort']
    ep = row['ego_progress']
    
    multiplicative_score = nc * dac
    weighted_score = (ttc * 5 + c * 2 + ep * 5) / (5 + 2 + 5)
    
    return multiplicative_score * weighted_score

def main():
    parser = argparse.ArgumentParser(description='Calculate PDMS scores from CSV file')
    parser.add_argument('--csv_file', help='Path to the CSV file')
    args = parser.parse_args()
    
    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    
    df['pdm_score'] = df.apply(calculate_pdms_score, axis=1)
    
    if len(df) > 1:
        avg_score = df['pdm_score'].iloc[:-1].mean()
        df.loc[df.index[-1], 'pdm_score'] = avg_score
    
    df.to_csv(csv_path, index=False)
    print(f"PDMS scores calculated and saved to {csv_path}")

if __name__ == "__main__":
    main()
