import pandas as pd
import os

# Define paths (resolve relative to this script's directory)
script_dir = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(script_dir, 'topoclass.json.gz')
output_path = os.path.join(script_dir, 'topoconnect_candidates_phase1.json.gz')

# Load the dataset
print(f"Loading data from {input_path}...")
df = pd.read_json(input_path)

# Filter for Topological Semimetals (HSPSM and HSLSM)
print("Filtering for HSPSM and HSLSM...")
candidates = df[df['MAT_TYPE'].isin(['HSPSM', 'HSLSM'])].copy()

# Calculate statistics
total_original = len(df)
total_candidates = len(candidates)
counts = candidates['MAT_TYPE'].value_counts()
hspsm_count = int(counts.get('HSPSM', 0))
hslsm_count = int(counts.get('HSLSM', 0))

print(f"Original total: {total_original}")
print(f"Filtered candidates: {total_candidates}")
print(f"HSPSM count: {hspsm_count}")
print(f"HSLSM count: {hslsm_count}")

# Save the filtered dataset
print(f"Saving filtered data to {output_path}...")
candidates.to_json(output_path, compression='gzip')

print(f"\nDone. {len(candidates.columns)} columns preserved.")
print(f"Output: {output_path}")
