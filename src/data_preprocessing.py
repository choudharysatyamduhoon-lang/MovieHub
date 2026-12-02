import pandas as pd
import os

def preprocess_data(input_path, output_path):

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    df = pd.read_csv(input_path, on_bad_lines='skip')

    if df.empty:
        raise ValueError("Dataset is empty or invalid")

    # Remove duplicate movie titles and reset index so positions stay aligned
    df.drop_duplicates(subset="title", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Clean genres
    df["genres"] = df["genres"].fillna("").astype(str).str.replace("|", " ", regex=False)

    df.to_csv(output_path, index=False)
    return df
