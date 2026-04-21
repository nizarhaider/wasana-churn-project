from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = ROOT / "dataset" / "telco_llm_transcript_outputs.csv"
OUTPUT_DIR = ROOT / "derived_assets" / "transcript_inputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = OUTPUT_DIR / "telco_transcript_source.csv"


def main():
    df = pd.read_csv(SOURCE_CSV)
    transcript_source = df[
        [
            "interaction_id",
            "customer_id",
            "interaction_date",
            "call_sequence_6m",
            "transcript",
        ]
    ].copy()

    transcript_source.to_csv(OUTPUT_CSV, index=False)
    print(OUTPUT_CSV)
    print(f"rows={len(transcript_source)}")


if __name__ == "__main__":
    main()
