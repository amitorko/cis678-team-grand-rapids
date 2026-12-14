"""
Preprocess NHTSA CRSS 2024 (accident / vehicle / person) into one occupant-level CSV
for injury-severity modelling.

Output (in ./preprocessed/):
  crss2024_occupants.csv   one row per motor-vehicle occupant with a known injury label
  features.json            feature lists (categorical / numeric / binary / context) for pipelines
  data_dictionary.csv      code -> label for every original CRSS column kept
  README.md                what was kept, dropped and why

Run:  python preprocess.py            (needs pandas, numpy, scikit-learn)

The shared CSV is deliberately NOT encoded, imputed or scaled. Do that inside each
model's pipeline, fitted on training folds only.

PROVISIONAL DECISIONS (team may revise; flip the constants below):
  1. Unknown-severity rows dropped; INJSEV_IM kept only as meta_ column.
  2. TOWED and DRUGS dropped; DEFORMED and DRINKING kept.
  3. 5-class target kept, plus a 4-class convenience target (Serious+Fatal merged).
  4. Test split + CV folds pre-assigned (grouped by crash, stratified, fixed seed).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_CV_FOLDS = 5
TEST_FRACTION_FOLDS = 5          # 1 of 5 grouped folds -> ~20% test
USE_IMPUTED_TARGET = False       # decision 1
KEEP_DEFORMED = True             # decision 2
KEEP_DRINKING = True             # decision 2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "preprocessed"

# --------------------------------------------------------------------------------------
# Feature selection
# --------------------------------------------------------------------------------------
PERSON_CAT = ["SEX", "PER_TYP", "SEAT_POS", "REST_USE", "REST_MIS", "HELM_USE",
              "HELM_MIS", "AIR_BAG", "EJECTION"] + (["DRINKING"] if KEEP_DRINKING else [])
PERSON_NUM = ["AGE"]

VEHICLE_CAT = [
    # what the vehicle is
    "BODY_TYP", "VPICBODYCLASS", "GVWR_FROM", "GVWR_TO", "MAKE", "TOW_VEH", "TRLR1GVWR",
    "V_CONFIG", "CARGO_BT", "HAZ_INV", "HAZ_PLAC", "HAZ_REL", "BUS_USE", "SPEC_USE",
    "EMER_USE", "UNITTYPE",
    # what happened to it
    "HIT_RUN", "IMPACT1", "ROLLOVER", "ROLINLOC", "UNDEROVERRIDE", "FIRE_EXP", "M_HARM",
    "J_KNIFE",
    # speed / roadway as seen by this vehicle
    "SPEEDREL", "VNUM_LAN", "VTRAFWAY", "VALIGN", "VPROFILE", "VSURCOND", "VTRAFCON",
    "VTCONT_F",
    # pre-crash
    "P_CRASH1", "P_CRASH2", "P_CRASH3", "PCRASH4", "PCRASH5", "VEH_ALCH", "DR_PRES",
    "ACC_TYPE",
] + (["DEFORMED"] if KEEP_DEFORMED else [])
VEHICLE_NUM = ["MOD_YEAR", "NUMOCCS", "TRAV_SP", "VSPD_LIM"]

ACCIDENT_CAT = ["REGION", "URBANICITY", "MONTH", "DAY_WEEK", "HOUR", "HARM_EV",
                "MAN_COLL", "RELJCT1", "RELJCT2", "TYP_INT", "REL_ROAD", "WRK_ZONE",
                "LGT_COND", "WEATHER", "INT_HWY", "SCH_BUS", "ALCOHOL"]
ACCIDENT_NUM = ["VE_TOTAL", "VE_FORMS", "PVH_INVL", "PERMVIT", "PEDS", "PERNOTMVIT"]

# Column-specific unknown codes for numeric columns -> NaN
NUMERIC_UNKNOWN = {
    "AGE": [998, 999],
    "MOD_YEAR": [9998, 9999],
    "NUMOCCS": [99],
    "TRAV_SP": [998, 999],
    "VSPD_LIM": [98, 99],
}
TRAV_SP_OVER_151 = 997            # "greater than 151 mph" -> capped at 152

# Documented exclusions (for README); everything not selected above is dropped anyway.
EXCLUDED = {
    "Leakage: sampling design defined by injury severity":
        ["STRATUM", "PSUSTRAT", "PJ", "PSU", "PSU_VAR", "WEIGHT (kept as meta_weight, not a feature)"],
    "Leakage: crash/vehicle-level injury outcomes":
        ["MAX_SEV", "MAXSEV_IM", "NUM_INJ", "NO_INJ_IM", "MAX_VSEV", "MXVSEV_IM",
         "NUM_INJV", "NUMINJ_IM"],
    "Leakage: target or consequence of injury":
        ["INJSEV_IM (kept as meta_injsev_im, not a feature)", "HOSPITAL"],
    "Leakage: alcohol/drug testing given mostly to badly injured people":
        ["ATST_TYP", "ALC_RES", "ALC_STATUS", "DRUGS"],
    "Post-crash outcome (decision 2)": ["TOWED"],
    "NHTSA model-imputed copies (may use injury info); raw columns used instead":
        ["all *_IM columns"],
    "Redundant text labels (moved to data_dictionary.csv)": ["all *NAME columns"],
    "Constant / no information": ["YEAR", "MINUTE", "DEVTYPE", "DEVMOTOR", "STR_VEH",
                                  "LOCATION"],
    "Identifiers / very high cardinality":
        ["VIN", "TRLR1VIN", "TRLR2VIN", "TRLR3VIN", "DR_ZIP", "MCARR_ID", "MCARR_I1",
         "MCARR_I2", "HAZ_ID", "HAZ_CNO", "MODEL", "VPICMODEL", "MAK_MOD", "VPICMAKE",
         "ICFINALBODY", "TRLR2GVWR", "TRLR3GVWR"],
    "Duplicated in another file (one copy kept: accident > vehicle > person)":
        ["REGION, URBANICITY, MONTH, HOUR, HARM_EV, MAN_COLL, VE_FORMS, SCH_BUS in vehicle/person",
         "MOD_YEAR, BODY_TYP, MAKE, GVWR, ROLLOVER, IMPACT1, FIRE_EXP, SPEC_USE, EMER_USE in person"],
}

SEVERITY_LABELS = {0: "No apparent injury (O)", 1: "Possible injury (C)",
                   2: "Suspected minor injury (B)", 3: "Suspected serious injury (A)",
                   4: "Fatal (K)"}


def acc_type_group(code):
    """Official CRSS crash-type categories (ACC_TYPE code ranges)."""
    if pd.isna(code):
        return np.nan
    c = int(code)
    if 1 <= c <= 16:
        return 1   # Single driver
    if 20 <= c <= 49:
        return 2   # Same trafficway, same direction
    if 50 <= c <= 67:
        return 3   # Same trafficway, opposite direction
    if 68 <= c <= 85:
        return 4   # Change trafficway, vehicle turning
    if 86 <= c <= 91:
        return 5   # Intersecting paths
    if c in (92, 93):
        return 6   # Backing
    return 9       # No impact (0), other (98), unknown (99)


ACC_GROUP_LABELS = {1: "Single driver", 2: "Same trafficway, same direction",
                    3: "Same trafficway, opposite direction",
                    4: "Change trafficway, vehicle turning", 5: "Intersecting paths",
                    6: "Backing", 9: "Other / unknown"}


def load():
    kw = dict(low_memory=False)
    acc = pd.read_csv(ROOT / "accident.csv", **kw)
    veh = pd.read_csv(ROOT / "vehicle.csv", **kw)
    per = pd.read_csv(ROOT / "person.csv", **kw)
    return acc, veh, per


def build_dictionary(acc, veh, per, kept_cols):
    rows = []
    for src_name, df in (("accident", acc), ("vehicle", veh), ("person", per)):
        for col in df.columns:
            name_col = col + "NAME"
            if col in kept_cols and name_col in df.columns:
                pairs = df[[col, name_col]].dropna().drop_duplicates().sort_values(col)
                for code, label in pairs.itertuples(index=False):
                    rows.append((col, src_name, code, label))
        kept_cols = kept_cols - set(df.columns)   # first file wins
    return pd.DataFrame(rows, columns=["column", "source_file", "code", "label"])


def context_features(veh):
    """Features describing the OTHER vehicles in the same crash (no target info used)."""
    v = veh[["CASENUM", "VEH_NO", "BODY_TYP", "GVWR_TO", "TRAV_SP", "MOD_YEAR"]].copy()
    v["is_large_truck"] = v["BODY_TYP"].between(60, 79).astype(int)
    v["is_bus"] = v["BODY_TYP"].between(50, 59).astype(int)
    v["is_light_truck_van_suv"] = v["BODY_TYP"].between(14, 49).astype(int)
    v["is_motorcycle"] = v["BODY_TYP"].between(80, 89).astype(int)
    v["gvwr_class"] = v["GVWR_TO"].where(v["GVWR_TO"].between(11, 18))
    v["speed"] = v["TRAV_SP"].replace(TRAV_SP_OVER_151, 152).where(
        ~v["TRAV_SP"].isin(NUMERIC_UNKNOWN["TRAV_SP"]))

    g = v.groupby("CASENUM")
    tot = g.agg(n=("VEH_NO", "size"), truck=("is_large_truck", "sum"),
                bus=("is_bus", "sum"), lt=("is_light_truck_van_suv", "sum"),
                moto=("is_motorcycle", "sum"))
    v = v.join(tot, on="CASENUM")
    out = pd.DataFrame({"CASENUM": v["CASENUM"], "VEH_NO": v["VEH_NO"]})
    out["ctx_n_other_vehicles"] = v["n"] - 1
    out["ctx_other_large_truck"] = ((v["truck"] - v["is_large_truck"]) > 0).astype(int)
    out["ctx_other_bus"] = ((v["bus"] - v["is_bus"]) > 0).astype(int)
    out["ctx_other_light_truck_van_suv"] = ((v["lt"] - v["is_light_truck_van_suv"]) > 0).astype(int)
    out["ctx_other_motorcycle"] = ((v["moto"] - v["is_motorcycle"]) > 0).astype(int)

    # max over the other vehicles: self-join, drop self, aggregate
    pair = v[["CASENUM", "VEH_NO"]].merge(
        v[["CASENUM", "VEH_NO", "gvwr_class", "speed"]], on="CASENUM", suffixes=("", "_o"))
    pair = pair[pair["VEH_NO"] != pair["VEH_NO_o"]]
    mx = pair.groupby(["CASENUM", "VEH_NO"]).agg(
        ctx_other_max_gvwr_class=("gvwr_class", "max"),
        ctx_other_max_trav_sp=("speed", "max")).reset_index()
    out = out.merge(mx, on=["CASENUM", "VEH_NO"], how="left")
    own_gvwr = v["gvwr_class"].to_numpy()
    out["ctx_gvwr_class_diff"] = out["ctx_other_max_gvwr_class"] - own_gvwr
    return out


def assign_splits(df, target):
    groups = df["id_casenum"].to_numpy()
    y = df[target].to_numpy()
    outer = StratifiedGroupKFold(n_splits=TEST_FRACTION_FOLDS, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(np.zeros(len(df)), y, groups))
    split = np.array(["train"] * len(df), dtype=object)
    split[test_idx] = "test"
    fold = np.full(len(df), -1, dtype=int)
    inner = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, val_idx) in enumerate(inner.split(np.zeros(len(train_idx)), y[train_idx],
                                                 groups[train_idx])):
        fold[train_idx[val_idx]] = k
    df["split"] = split
    df["cv_fold"] = fold
    return df


def main():
    OUT.mkdir(exist_ok=True)
    acc, veh, per = load()
    print(f"loaded accident={len(acc):,} vehicle={len(veh):,} person={len(per):,}")

    # ---- rows: motor-vehicle occupants with a usable label --------------------------
    p = per[per["PER_TYP"].isin([1, 2, 9])].copy()
    n_occ = len(p)
    if USE_IMPUTED_TARGET:
        p["target"] = p["INJSEV_IM"]
        p = p[p["target"].between(0, 4)]
    else:
        p = p[p["INJ_SEV"].between(0, 4)]
        p["target"] = p["INJ_SEV"]
    print(f"occupants={n_occ:,}  with usable label={len(p):,}")

    # ---- merge ----------------------------------------------------------------------
    p = p[["CASENUM", "VEH_NO", "PER_NO", "WEIGHT", "INJSEV_IM", "target"]
          + PERSON_CAT + PERSON_NUM]
    v = veh[["CASENUM", "VEH_NO"] + VEHICLE_CAT + VEHICLE_NUM]
    a = acc[["CASENUM"] + ACCIDENT_CAT + ACCIDENT_NUM]
    df = p.merge(v, on=["CASENUM", "VEH_NO"], how="left", validate="many_to_one",
                 indicator="_mv")
    assert (df["_mv"] == "both").all(), "occupant without a vehicle row"
    df = df.drop(columns="_mv").merge(a, on="CASENUM", how="left", validate="many_to_one",
                                      indicator="_ma")
    assert (df["_ma"] == "both").all(), "occupant without a crash row"
    df = df.drop(columns="_ma")
    df = df.merge(context_features(veh), on=["CASENUM", "VEH_NO"], how="left")

    # ---- numeric unknown codes -> NaN ---------------------------------------------
    df["TRAV_SP"] = df["TRAV_SP"].replace(TRAV_SP_OVER_151, 152)
    for col, codes in NUMERIC_UNKNOWN.items():
        df[col] = df[col].where(~df[col].isin(codes)).astype(float)

    # ---- engineered features (no target information) ------------------------------
    df["veh_age"] = (2024 - df["MOD_YEAR"]).clip(lower=0)
    df = df.drop(columns="MOD_YEAR")
    df["is_driver"] = (df["PER_TYP"] == 1).astype(int)
    df["is_weekend"] = df["DAY_WEEK"].isin([1, 7]).astype(int)
    df["is_night"] = np.where(df["HOUR"] == 99, np.nan,
                              df["HOUR"].isin([0, 1, 2, 3, 4, 5, 20, 21, 22, 23]).astype(float))
    df["multi_vehicle"] = (df["VE_TOTAL"] > 1).astype(int)
    df["acc_type_group"] = df["ACC_TYPE"].map(acc_type_group)
    num_cols = PERSON_NUM + ["veh_age", "NUMOCCS", "TRAV_SP", "VSPD_LIM"]
    for col in num_cols:
        df[f"miss_{col}"] = df[col].isna().astype(int)

    # ---- targets / ids / meta ---------------------------------------------------------
    df["target_5class"] = df.pop("target").astype(int)
    df["target_4class"] = df["target_5class"].clip(upper=3)   # 3 = Serious or Fatal
    df = df.rename(columns={"CASENUM": "id_casenum", "VEH_NO": "id_veh_no",
                            "PER_NO": "id_per_no", "WEIGHT": "meta_weight",
                            "INJSEV_IM": "meta_injsev_im"})

    # ---- drop features that are constant among the kept rows ----------------------
    cat_cols = PERSON_CAT + VEHICLE_CAT + ACCIDENT_CAT + ["acc_type_group"]
    bin_cols = ["is_driver", "is_weekend", "is_night", "multi_vehicle"] + \
               [f"miss_{c}" for c in num_cols]
    num_cols = num_cols + ACCIDENT_NUM
    ctx_cols = [c for c in df.columns if c.startswith("ctx_")]
    constant = [c for c in cat_cols + bin_cols + num_cols + ctx_cols
                if df[c].nunique(dropna=False) <= 1]
    if constant:
        print("dropping constant columns:", constant)
        df = df.drop(columns=constant)
    keep = lambda cols: [c for c in cols if c not in constant]
    cat_cols, bin_cols, num_cols, ctx_cols = map(keep, (cat_cols, bin_cols, num_cols, ctx_cols))

    # ---- splits -------------------------------------------------------------------
    df = assign_splits(df, "target_5class")

    # ---- order + write --------------------------------------------------------------
    id_cols = ["id_casenum", "id_veh_no", "id_per_no"]
    meta_cols = ["meta_weight", "meta_injsev_im"]
    tgt_cols = ["target_5class", "target_4class"]
    split_cols = ["split", "cv_fold"]
    order = id_cols + tgt_cols + split_cols + meta_cols + cat_cols + num_cols + bin_cols + ctx_cols
    assert set(order) == set(df.columns), set(df.columns) ^ set(order)
    df = df[order].sort_values(id_cols).reset_index(drop=True)
    for c in cat_cols:
        df[c] = df[c].astype("Int64")
    df.to_csv(OUT / "crss2024_occupants.csv", index=False)

    features = {
        "target": "target_5class",
        "target_alternatives": ["target_4class"],
        "group_id": "id_casenum",
        "split_column": "split", "cv_fold_column": "cv_fold",
        "categorical": cat_cols,
        "numeric": num_cols,
        "binary": bin_cols,
        "context_other_vehicles": ctx_cols,
        "borderline_features": [c for c in ["DEFORMED", "M_HARM"] if c in cat_cols],
        "never_use_as_features": id_cols + meta_cols + tgt_cols + split_cols,
        "severity_labels": SEVERITY_LABELS,
        "acc_type_group_labels": ACC_GROUP_LABELS,
    }
    (OUT / "features.json").write_text(json.dumps(features, indent=2))

    kept_orig = set(PERSON_CAT + PERSON_NUM + VEHICLE_CAT + VEHICLE_NUM + ACCIDENT_CAT
                    + ACCIDENT_NUM + ["INJ_SEV"])
    build_dictionary(acc, veh, per, kept_orig).to_csv(OUT / "data_dictionary.csv", index=False)

    # ---- summary --------------------------------------------------------------------
    print(f"\nwrote {len(df):,} rows x {df.shape[1]} cols  "
          f"({df['id_casenum'].nunique():,} crashes)")
    print(f"features: {len(cat_cols)} categorical, {len(num_cols)} numeric, "
          f"{len(bin_cols)} binary, {len(ctx_cols)} context")
    print("\nclass share by split:")
    print(pd.crosstab(df["split"], df["target_5class"], normalize="index").round(4))
    print("\nrows per cv_fold:", df.loc[df.split == "train", "cv_fold"].value_counts().sort_index().to_dict())
    tr = set(df.loc[df.split == "train", "id_casenum"])
    te = set(df.loc[df.split == "test", "id_casenum"])
    assert not tr & te, "crash appears in both train and test"
    print("no crash shared between train and test: OK")
    return df, features


if __name__ == "__main__":
    main()
