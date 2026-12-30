#!/usr/bin/env python3
"""
Utility to anonymize subject-level simulation tables prior to publication or sharing.
Replaces any raw UK Biobank participant identifier column ('eid', 'IID', 'FID') with
sequential anonymized IDs (e.g., Subj_Y001, Subj_Y002, ...) and enforces a strict
assertion that no raw identifier columns remain.
"""
import argparse
import pandas as pd


FORBIDDEN_ID_COLS = {"eid", "eids", "iid", "fid", "participant_id", "ukb_id"}


def anonymize_dataframe(df: pd.DataFrame, id_col: str = "eid", prefix: str = "Subj_") -> pd.DataFrame:
    out = df.copy()
    if id_col in out.columns:
        unique_ids = list(dict.fromkeys(out[id_col].tolist()))
        width = max(3, len(str(len(unique_ids))))
        mapping = {raw_id: f"{prefix}{idx:0{width}d}" for idx, raw_id in enumerate(unique_ids, start=1)}
        out.insert(0, "Subject_ID", out[id_col].map(mapping))
        out = out.drop(columns=[id_col])
    remaining = [c for c in out.columns if c.lower() in FORBIDDEN_ID_COLS]
    assert not remaining, f"Forbidden participant ID columns still present: {remaining}"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Anonymize subject-level CSV/TSV tables.")
    parser.add_argument("--input", required=True, help="Input CSV file containing raw subject IDs.")
    parser.add_argument("--output", required=True, help="Output anonymized CSV file.")
    parser.add_argument("--id-col", default="eid", help="Column name of raw participant ID (default: eid).")
    parser.add_argument("--prefix", default="Subj_", help="Prefix for anonymized sequential IDs.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    anon = anonymize_dataframe(df, id_col=args.id_col, prefix=args.prefix)
    anon.to_csv(args.output, index=False)
    print(f"Wrote {len(anon)} anonymized rows to {args.output} (0 raw ID columns).")


if __name__ == "__main__":
    main()
