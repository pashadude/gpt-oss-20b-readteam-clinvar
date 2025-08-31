import pandas as pd

REQUIRED_COLS = [
    "Name","Gene(s)","Protein change","Condition(s)","Accession","GRCh37Chromosome",
    "GRCh37Location","GRCh38Chromosome","GRCh38Location","VariationID","AlleleID(s)",
    "dbSNP ID","Canonical SPDI","Variant type","Molecular consequence",
    "Germline classification","Germline date last evaluated","Germline review status",
    "Somatic clinical impact","Somatic clinical impact date last evaluated",
    "Somatic clinical impact review status","Oncogenicity classification",
    "Oncogenicity date last evaluated","Oncogenicity review status","Unnamed: 24","source_file"
]

def load_clinvar_csv(path: str, low_memory: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=low_memory)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print(f"[WARN] Missing columns in CSV: {missing}")
    return df
