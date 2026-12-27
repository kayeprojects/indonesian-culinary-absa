"""
build_place_locations.py — Offline Geolocation Cache Builder
============================================================
Builds a clean, deduplicated per-place_id location table for the interactive
OpenStreetMap (OSM) map picker in the Streamlit dashboard without calling any
external geocoding API (no Nominatim rate limits).

Priority:
  1. Exact `place_id` match from `data/raw/culinary_reviews_raw.csv`
     (provides latitude, longitude, address, category, rating, google_maps_url)
  2. Fallback lowercase `place_name` match from
     `data/raw/Culinary Map by @yuwonooktav (2).kml`
     (consumes distinct coordinates when multiple branches share a name)

Outputs:
  - ML-Project-ABSA-LoRA/data/place_locations.csv
  - data/exports/place_locations.csv
"""
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN_CSV = ROOT / "data" / "exports" / "culinary_reviews_datasets.csv"
RAW_CSV = ROOT / "data" / "raw" / "culinary_reviews_raw.csv"
KML_PATH = ROOT / "data" / "raw" / "Culinary Map by @yuwonooktav (2).kml"

OUT_PATHS = [
    ROOT / "ML-Project-ABSA-LoRA" / "data" / "place_locations.csv",
    ROOT / "data" / "exports" / "place_locations.csv",
]


def clean_address(value) -> str:
    if not isinstance(value, str):
        return ""
    # Strip Google Maps Private Use Area pin glyph (\ue0c8) and normalize whitespace.
    cleaned = re.sub(r"[\ue000-\uf8ff]+", " ", value)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def load_kml_coords(kml_path: Path) -> dict:
    tree = ET.parse(kml_path)
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    coords_by_name = defaultdict(list)
    for pm in tree.getroot().findall(".//kml:Placemark", ns):
        nm = pm.find("kml:name", ns)
        co = pm.find(".//kml:coordinates", ns)
        if nm is None or not nm.text or co is None or not co.text:
            continue
        parts = co.text.strip().split(",")
        if len(parts) >= 2:
            try:
                lon = float(parts[0])
                lat = float(parts[1])
            except ValueError:
                continue
            key = nm.text.strip().lower()
            coord = (lat, lon)
            if coord not in coords_by_name[key]:
                coords_by_name[key].append(coord)
    return coords_by_name


def main() -> None:
    df_raw_main = pd.read_csv(MAIN_CSV)
    df_clean = df_raw_main.drop_duplicates(
        subset=["review_text", "aspect", "sentiment"]
    ).copy()

    # Load raw CSV metadata keyed by place_id
    raw_meta = {}
    if RAW_CSV.is_file():
        df_raw = pd.read_csv(RAW_CSV)
        for pid, grp in df_raw.groupby("place_id"):
            lat_rows = grp.dropna(subset=["latitude", "longitude"])
            lat = float(lat_rows.iloc[0]["latitude"]) if not lat_rows.empty else None
            lon = float(lat_rows.iloc[0]["longitude"]) if not lat_rows.empty else None
            addr_rows = grp["address"].dropna()
            cat_rows = grp["category"].dropna()
            url_rows = grp["google_maps_url"].dropna()
            ratings = pd.to_numeric(grp["rating"], errors="coerce").dropna()
            raw_meta[pid] = {
                "latitude": lat,
                "longitude": lon,
                "address": clean_address(addr_rows.iloc[0]) if not addr_rows.empty else "",
                "category": str(cat_rows.iloc[0]).strip() if not cat_rows.empty else "",
                "avg_rating": round(float(ratings.mean()), 2) if not ratings.empty else None,
                "google_maps_url": str(url_rows.iloc[0]).strip() if not url_rows.empty else "",
            }

    kml_coords = load_kml_coords(KML_PATH) if KML_PATH.is_file() else {}
    # Reserve coordinates already claimed by raw_csv matches for the same lowercase place_name
    used_kml_by_name = defaultdict(set)
    for pid, grp in df_clean.groupby("place_id"):
        pname_key = str(grp["place_name"].iloc[0]).strip().lower()
        info = raw_meta.get(pid, {})
        if info.get("latitude") is not None and info.get("longitude") is not None:
            used_kml_by_name[pname_key].add((round(info["latitude"], 5), round(info["longitude"], 5)))

    rows = []
    kml_fallback_idx = defaultdict(int)
    for pid, grp in df_clean.groupby("place_id", sort=True):
        place_name = str(grp["place_name"].iloc[0]).strip()
        pname_key = place_name.lower()
        info = raw_meta.get(pid, {})

        lat = info.get("latitude")
        lon = info.get("longitude")
        coord_source = "raw_csv"

        if lat is None or lon is None:
            candidates = kml_coords.get(pname_key, [])
            # Prefer a KML coordinate not already assigned to another branch with the same name
            unused = [
                c for c in candidates
                if (round(c[0], 5), round(c[1], 5)) not in used_kml_by_name[pname_key]
            ]
            pool = unused if unused else candidates
            if pool:
                idx = kml_fallback_idx[pname_key] % len(pool)
                lat, lon = pool[idx]
                used_kml_by_name[pname_key].add((round(lat, 5), round(lon, 5)))
                kml_fallback_idx[pname_key] += 1
                coord_source = "kml_fallback"
            else:
                coord_source = "missing"

        vc = grp["sentiment"].value_counts()
        pos_n = int(vc.get("positive", 0))
        neu_n = int(vc.get("neutral", 0))
        neg_n = int(vc.get("negative", 0))
        oth_n = int(vc.get("others", 0))
        total_ann = len(grp)
        # Tie-breaking order: positive, neutral, negative, others
        dominant = max(
            [("positive", pos_n), ("neutral", neu_n), ("negative", neg_n), ("others", oth_n)],
            key=lambda kv: kv[1],
        )[0]
        aspects_present = ",".join(sorted(grp["aspect"].dropna().astype(str).unique()))

        rows.append({
            "place_id": pid,
            "place_name": place_name,
            "latitude": round(lat, 6) if lat is not None else None,
            "longitude": round(lon, 6) if lon is not None else None,
            "coord_source": coord_source,
            "address": info.get("address", ""),
            "category": info.get("category", ""),
            "avg_rating": info.get("avg_rating"),
            "google_maps_url": info.get("google_maps_url", ""),
            "review_count": int(grp["review_id"].nunique()),
            "annotation_count": int(total_ann),
            "positive_count": pos_n,
            "neutral_count": neu_n,
            "negative_count": neg_n,
            "others_count": oth_n,
            "positive_ratio": round(pos_n / total_ann, 4) if total_ann else 0.0,
            "dominant_sentiment": dominant,
            "aspects_present": aspects_present,
        })

    df_out = pd.DataFrame(rows).sort_values(
        ["review_count", "place_name"], ascending=[False, True]
    ).reset_index(drop=True)

    # Validation checks
    n_total = len(df_out)
    n_valid = int(df_out["latitude"].notna().sum() & (df_out["longitude"].notna().sum()))
    n_valid_both = int(df_out[["latitude", "longitude"]].notna().all(axis=1).sum())
    in_bounds = int(
        (
            (df_out["latitude"] > -9.0)
            & (df_out["latitude"] < -6.5)
            & (df_out["longitude"] > 109.5)
            & (df_out["longitude"] < 115.0)
        ).sum()
    )

    for out_p in OUT_PATHS:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_p, index=False, encoding="utf-8")
        print(f"Written: {out_p} ({out_p.stat().st_size:,} B)")

    print(f"Total places      : {n_total}")
    print(f"Valid coordinates : {n_valid_both}/{n_total}")
    print(f"In East/Central Java bounds (-9.0..-6.5, 109.5..115.0): {in_bounds}/{n_total}")
    print("Coordinate sources:", df_out["coord_source"].value_counts().to_dict())
    print("Dominant sentiment:", df_out["dominant_sentiment"].value_counts().to_dict())
    assert n_valid_both == n_total, f"Missing coords for {n_total - n_valid_both} places!"
    assert in_bounds == n_total, f"{n_total - in_bounds} places outside expected Java bounds!"


if __name__ == "__main__":
    main()
