"""Build brief clinical profiles for the 32 cases in the Pages forecasting experiment.

Use the two pinned bundles and pyarrow from the forecasting quickstart:
    python scripts/pages/build_patient_profiles.py --benchmark downloads/SEEK-benchmark --dataset downloads/SEEK-dataset
Only the ED discharge cohort and held-out MEDS shard are read. The profiles use
encounter-specific records through discharge and separately dated prior history.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
COHORT_FILE = "panels/shared_future/ed_discharge/future_cohort.parquet"
COHORT_SHA = "16d48da8d07c865832b38cfe512f188efeed4496633be8d3182301a01653f028"
MEDS_FILE = "data/held_out/0.parquet"
MEDS_SHA = "6bf1af40dadfdc655effc58f65363e14c8563a4ec6e98d1f3f12ac84cf9c0937"

# Each profile has a selector title, an index-visit observation and (optionally)
# an earlier-history observation. Codes immediately following each observation
# must be present in its respective time window. A procedure or medication entry
# says what was recorded, without assigning an indication or treatment response.
PROFILES = [
    ("Appendicitis", "The ED record lists appendicitis.", "ICD10CM//K37"),
    ("Thigh laceration", "The ED record lists a thigh laceration, wound closure and naproxen.", "ICD10CM//S71.119A CPT//12001 ATC//M01AE02"),
    ("Neck sprain", "A cervical ligament sprain and naproxen were recorded at the ED visit.", "ICD10CM//S13.4XXA ATC//M01AE02",
     "Earlier visits documented epilepsy.", "ICD10CM//G40.909"),
    ("Neck sprain", "The ED visit documented a cervical ligament sprain.", "ICD10CM//S13.4XXA",
     "Earlier visits documented hypertension.", "ICD10CM//I10"),
    ("Lower-leg fracture", "The ED record includes a lower-leg fracture, ankle X-ray and leg splint.", "ICD10CM//S82.90XA CPT//73600 CPT//29505",
     "Scoliosis appeared in the earlier history.", "ICD10CM//M41.129"),
    ("Hip fracture", "The ED record lists a femoral neck fracture, a pelvic X-ray and acetaminophen.", "ICD10CM//S72.009A CPT//72170 ATC//N02BE01"),
    ("Chronic pain", "Chronic pain was the recorded reason for this ED visit.", "CHIEF_COMPLAINT//82423001",
     "Earlier visits documented chronic migraine.", "ICD10CM//G43.719"),
    ("Heart failure", "Heart failure was the recorded reason for the ED visit, which included chest imaging and an NT-proBNP measurement.", "CHIEF_COMPLAINT//88805009 CPT//71023 LOINC//33762-6",
     "Earlier records included anemia and prediabetes.", "ICD10CM//D64.9 ICD10CM//R73.03"),
    ("Wrist sprain", "A wrist sprain was recorded at the ED visit.", "ICD10CM//S63.509A",
     "The earlier record included an ankle sprain and a hand laceration.", "ICD10CM//S93.409A ICD10CM//S61.419A"),
    ("Heart failure", "Heart failure was the recorded reason for the ED visit. Chest imaging and a breathing treatment appear in the encounter.", "CHIEF_COMPLAINT//88805009 CPT//71023 CPT//94640",
     "Ischemic heart disease had been recorded previously.", "ICD10CM//I25.9"),
    ("Fracture with osteoporosis", "The ED record lists a lower-leg fracture and osteoporosis with a fracture. An ankle X-ray and leg splint were recorded.", "ICD10CM//S82.90XA ICD10CM//M80.00XA CPT//73600 CPT//29505",
     "Earlier visits documented type 2 diabetes.", "ICD10CM//E11.9"),
    ("Lower-leg fracture", "The ED record documents a lower-leg fracture, ankle X-ray, leg splint and acetaminophen.", "ICD10CM//S82.90XA CPT//73600 CPT//29505 ATC//N02BE01"),
    ("Heart attack", "The ED documented a non-ST-elevation myocardial infarction (NSTEMI).", "ICD10CM//I21.4",
     "Hypertension and ischemic heart disease were already in the record.", "ICD10CM//I10 ICD10CM//I25.9"),
    ("A1c and glucose testing", "The ED encounter included hemoglobin A1c and blood glucose measurements.", "LOINC//4548-4 LOINC//2339-0",
     "Prediabetes, epilepsy and lung cancer had been recorded before this visit.", "ICD10CM//R73.03 ICD10CM//G40.909 ICD10CM//C34.90"),
    ("Pregnancy care", "The ED record includes a pregnancy visit and a procedure to prepare the cervix for dilation.", "CHIEF_COMPLAINT//72892002 CPT//59200",
     "Preeclampsia was documented before this encounter.", "ICD10CM//O14.90"),
    ("Hip fracture", "A femoral neck fracture, pelvic X-ray and bone-density ultrasound appear in the ED record.", "ICD10CM//S72.009A CPT//72170 CPT//76977",
     "Earlier visits documented hypertension.", "ICD10CM//I10"),
    ("Hand fracture", "The ED documented a hand fracture. Wrist imaging and acetaminophen appear in the same encounter.", "ICD10CM//S62.90XA CPT//73100 ATC//N02BE01"),
    ("Wrist sprain", "The ED record lists a wrist sprain and ibuprofen.", "ICD10CM//S63.509A ATC//C01EB16"),
    ("Ankle sprain", "The ED recorded an ankle sprain and ibuprofen.", "ICD10CM//S93.409A ATC//C01EB16"),
    ("Chronic pain", "Chronic pain was the recorded reason for the ED visit, and oxycodone appears in the encounter.", "CHIEF_COMPLAINT//82423001 ATC//N02AA05",
     "Chronic sinusitis had appeared in the earlier record.", "ICD10CM//J32.9"),
    ("Ankle sprain", "The ED record lists an ankle sprain and acetaminophen.", "ICD10CM//S93.409A ATC//N02BE01"),
    ("Allergic reaction", "An acute allergic reaction was recorded at the ED visit, along with a medication injection.", "CHIEF_COMPLAINT//241929008 CPT//96372",
     "Earlier care documented atopic dermatitis.", "ICD10CM//L20.9"),
    ("Burn injury", "The reason recorded for the ED visit was a burn. Naproxen appears in the same encounter.", "CHIEF_COMPLAINT//48333001 ATC//M01AE02"),
    ("Lower-leg fracture", "The ED record documents a lower-leg fracture, ankle X-ray and leg splint.", "ICD10CM//S82.90XA CPT//73600 CPT//29505"),
    ("Concussion", "The ED documented a concussion without loss of consciousness.", "ICD10CM//S06.0X0A",
     "Earlier records included Alzheimer disease and stage 4 chronic kidney disease.", "ICD10CM//G30.9 ICD10CM//N18.4"),
    ("Acute cholecystitis", "The ED encounter records acute gallbladder inflammation, abdominal ultrasound and laparoscopic gallbladder removal.", "ICD10CM//K81.0 CPT//76705 CPT//47562"),
    ("Vaginal delivery", "The encounter records pregnancy and a vaginal delivery.", "CHIEF_COMPLAINT//72892002 CPT//59409",
     "Eclampsia had been recorded before this visit.", "ICD10CM//O15.00"),
    ("Ankle sprain", "An ankle sprain and acetaminophen appear in the ED record.", "ICD10CM//S93.409A ATC//N02BE01",
     "Earlier visits documented type 2 diabetes with kidney involvement.", "ICD10CM//E11.21"),
    ("Lower-leg fracture", "The ED recorded a lower-leg fracture and a leg splint.", "ICD10CM//S82.90XA CPT//29505",
     "A heart attack and anemia were documented earlier.", "ICD10CM//I21.4 ICD10CM//D64.9"),
    ("Asthma", "Asthma was the recorded reason for this ED visit.", "CHIEF_COMPLAINT//195967001",
     "Earlier visits documented asthma, chronic sinusitis and prediabetes.", "ICD10CM//J45.909 ICD10CM//J32.9 ICD10CM//R73.03"),
    ("Obstetric repair", "The ED encounter records pregnancy and an obstetric repair associated with delivery.", "CHIEF_COMPLAINT//72892002 CPT//59300"),
    ("Kidney function and glucose testing", "The ED encounter included creatinine and glucose measurements and an estimated kidney filtration rate.", "LOINC//2160-0 LOINC//2345-7 LOINC//77147-7",
     "Earlier visits documented type 2 diabetes with kidney involvement and ischemic heart disease.", "ICD10CM//E11.21 ICD10CM//I25.9"),
]


def check(path, digest):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected release file: {path}")


def age_label(birth, at):
    months = (at.year - birth.year) * 12 + at.month - birth.month - (at.day < birth.day)
    if months < 0:
        raise ValueError("Discharge precedes date of birth")
    if months < 1:
        days = (at - birth).days
        return f"{days} day" if days == 1 else f"{days} days"
    if months < 12:
        return "1 month" if months == 1 else f"{months} months"
    years = months // 12
    return f"{years} year" if years == 1 else f"{years} years"


def build(benchmark, dataset):
    cohort_path, meds_path = benchmark / COHORT_FILE, dataset / MEDS_FILE
    check(cohort_path, COHORT_SHA)
    check(meds_path, MEDS_SHA)
    cols = ["selection_order", "evaluation_case_id", "subject_id", "index_encounter_id", "index_time"]
    cases = pq.read_table(cohort_path, columns=cols).sort_by("selection_order").slice(0, len(PROFILES)).to_pylist()
    if [row["selection_order"] for row in cases] != list(range(len(PROFILES))):
        raise ValueError("Unexpected case ordering")
    # Follow-up and prediction files are not inputs. Bound each subject's MEDS
    # rows before loading them, including for patients with overlapping visits.
    predicate = None
    for row in cases:
        before_discharge = ((ds.field("subject_id") == row["subject_id"]) &
                            (ds.field("time") <= row["index_time"]))
        predicate = before_discharge if predicate is None else predicate | before_discharge
    records = ds.dataset(meds_path).to_table(
        columns=["subject_id", "time", "code", "encounter_id"], filter=predicate
    ).to_pylist()
    by_subject = defaultdict(list)
    for entry in records:
        by_subject[entry["subject_id"]].append(entry)

    profiles = {}
    for case, spec in zip(cases, PROFILES):
        case_id, encounter = case["evaluation_case_id"], case["index_encounter_id"]
        rows = by_subject[case["subject_id"]]
        visit = [r for r in rows if r["encounter_id"] == encounter]
        start = [r["time"] for r in visit if r["code"] == "ENCOUNTER_START//EMERGENCY"]
        birth = [r["time"].date() for r in rows if r["code"] == "MEDS_BIRTH"]
        if len(start) != 1 or len(birth) != 1 or not any(
            r["code"] == "ENCOUNTER_END//EMERGENCY" and r["time"] == case["index_time"] for r in visit
        ):
            raise ValueError(f"Ambiguous birth or index ED encounter for {case_id}")
        prior = {r["code"] for r in rows if r["time"] < start[0] and r["encounter_id"] != encounter}
        title, visit_note, evidence, *history = spec
        if not set(evidence.split()) <= {r["code"] for r in visit}:
            raise ValueError(f"Index description lacks evidence for {case_id}")
        if history and not set(history[1].split()) <= prior:
            raise ValueError(f"Previous history lacks evidence for {case_id}")
        profiles[case_id] = {
            "title": title, "age": age_label(birth[0], case["index_time"].date()),
            "month": case["index_time"].strftime("%B %Y"),
            "summary": visit_note + (" " + history[0] if history else ""),
        }
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/lab/patient-profiles.js")
    args = parser.parse_args()
    profiles = build(args.benchmark, args.dataset)
    data = json.dumps(profiles, indent=2, ensure_ascii=False)
    args.output.write_text(
        "// Clinical descriptions of synthetic patients, derived from released pre-forecast MEDS events.\n"
        "// Generated by scripts/pages/build_patient_profiles.py. SEEK v0.0.0, Erkin Ötleş and contributors.\n"
        "// Data and descriptions: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).\n"
        "export const patientProfiles = " + data + ";\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
