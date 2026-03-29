import pandas as pd
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, '../archive', 'gazeta_val.jsonl')

def extract(count_ref, file_path=file_path):
    df = pd.read_json(file_path, lines=True)
    returned_df = df.sample(count_ref)
    return returned_df[['summary', 'text']].to_dict('records')