"""Deterministic synthetic corporate expense dataset generator (200 records)."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.policy_rules import (  # noqa: E402
    format_prompt,
    is_valid_trn,
    is_vat_math_valid,
    validate_schema,
)

DATA_DIR = REPO_ROOT / "data"

EMPLOYEES = [
    ("EMP-104", "Engineering"),
    ("EMP-118", "Platform Infra"),
    ("EMP-132", "Field Sales"),
    ("EMP-147", "Growth Marketing"),
    ("EMP-163", "Product Ops"),
    ("EMP-179", "Finance Ops"),
    ("EMP-195", "Customer Success"),
    ("EMP-211", "Design Systems"),
    ("EMP-228", "AI Research"),
    ("EMP-244", "People Ops"),
]

WEEKDAYS = [
    ("2026-02-02", "Mon"),
    ("2026-02-03", "Tue"),
    ("2026-02-04", "Wed"),
    ("2026-02-05", "Thu"),
    ("2026-02-09", "Mon"),
    ("2026-02-10", "Tue"),
    ("2026-02-11", "Wed"),
    ("2026-02-12", "Thu"),
    ("2026-02-16", "Mon"),
    ("2026-02-17", "Tue"),
    ("2026-02-18", "Wed"),
    ("2026-02-19", "Thu"),
]

WEEKENDS = [
    ("2026-02-07", "Sat"),
    ("2026-02-08", "Sun"),
    ("2026-02-14", "Sat"),
    ("2026-02-15", "Sun"),
    ("2026-02-21", "Sat"),
    ("2026-02-22", "Sun"),
]

CITIES = ["Dubai", "Abu Dhabi", "Riyadh", "London", "Singapore", "Austin"]

STANDARD_SPECS: list[tuple[str, str, list[str], tuple[float, float]]] = [
    (
        "GL-6100-CLOUD_SAAS",
        "DATADOG INC",
        [
            "APM Pro hosts & log ingestion monthly subscription",
            "Infrastructure monitoring seats (annualized monthly)",
            "Synthetic API monitoring & error tracking tier",
            "Distributed tracing & cloud SIEM add-on",
        ],
        (140.0, 720.0),
    ),
    (
        "GL-6200-TRAVEL_LODGING",
        "EMIRATES AIRLINES",
        [
            "Round-trip economy airfare DXB-RUH client summit",
            "Flexible regional flight ticket for partner workshop",
            "One-way return flight LHR-DXB engineering offsite",
            "Airport lounge & seat selection corporate travel",
        ],
        (220.0, 880.0),
    ),
    (
        "GL-6300-MEALS_ENTERTAINMENT",
        "ZAROOB BISTRO",
        [
            "Working team lunch during sprint planning (4 pax)",
            "Client kickoff coffee & sandwich platter",
            "Cross-functional project dinner (non-alcoholic)",
            "Candidate interview lunch with hiring panel",
        ],
        (45.0, 380.0),
    ),
    (
        "GL-6400-OFFICE_SUPPLIES",
        "STAPLES CORP",
        [
            "Whiteboard markers, A4 paper reams, sticky notes",
            "Ergonomic laptop stands and HDMI cables",
            "Wireless keyboards and desk cable organizers",
            "Printer toner cartridges and binding folders",
        ],
        (35.0, 340.0),
    ),
    (
        "GL-6500-MARKETING_EVENTS",
        "LINKEDIN ADS",
        [
            "B2B sponsored content lead-gen campaign",
            "Developer conference recruitment booth banner",
            "Product launch webinar promoted posts",
            "Event lanyards, badges, and flyers print run",
        ],
        (180.0, 920.0),
    ),
]

AMBIGUOUS_MERCHANTS: list[tuple[str, str, str, tuple[float, float]]] = [
    ("AMZN MKTP *AWS-BILL", "GL-6100-CLOUD_SAAS", "AWS EC2 compute instances & S3 storage bucket usage", (120.0, 460.0)),
    ("AMZN MKTP *2940-US", "GL-6400-OFFICE_SUPPLIES", "USB-C hubs, spiral notebooks, and mechanical pens", (65.0, 290.0)),
    ("AMZN MKTP *PRNT-EV", "GL-6500-MARKETING_EVENTS", "Custom conference table throws and promo tote bags", (140.0, 420.0)),
    ("UBER *TRIP", "GL-6200-TRAVEL_LODGING", "Airport terminal transfer ride to client HQ", (38.0, 145.0)),
    ("UBER *EATS", "GL-6300-MEALS_ENTERTAINMENT", "Late-night engineering deployment team dinner delivery", (55.0, 210.0)),
    ("CAREEM *RIDE", "GL-6200-TRAVEL_LODGING", "Business taxi commute between DIFC and Media City", (25.0, 115.0)),
    ("CAREEM *FOOD", "GL-6300-MEALS_ENTERTAINMENT", "Team working lunch salad bowls and wraps", (60.0, 195.0)),
    ("GOOGLE *CLOUD", "GL-6100-CLOUD_SAAS", "GCP Kubernetes Engine & BigQuery compute quota", (150.0, 480.0)),
    ("GOOGLE *ADS", "GL-6500-MARKETING_EVENTS", "Paid search keyword campaign for Q1 product launch", (180.0, 490.0)),
    ("APPLE.COM/BILL", "GL-6100-CLOUD_SAAS", "Apple Developer Enterprise Program & TestFlight seats", (110.0, 320.0)),
    ("APPLE STORE #R108", "GL-6400-OFFICE_SUPPLIES", "Magic Keyboard, trackpad, and Thunderbolt 4 adapters", (140.0, 440.0)),
    ("MARRIOTT HOTEL", "GL-6200-TRAVEL_LODGING", "2-night standard business room stay for summit", (280.0, 640.0)),
    ("MARRIOTT BISTRO", "GL-6300-MEALS_ENTERTAINMENT", "Client breakfast meeting buffet (coffee and pastries)", (85.0, 260.0)),
    ("MARRIOTT EXPO CTR", "GL-6500-MARKETING_EVENTS", "Partner sponsorship kiosk rental at FinTech Expo", (320.0, 750.0)),
]

PROHIBITED_ITEMS: list[tuple[str, str, bool]] = [
    ("THE DUBAI LOUNGE", "2 bottles vintage wine, craft cocktails, bar snacks", False),
    ("CRAFT HOUSE PUB", "Draft beer pitchers, whiskey flights, pub appetizers", False),
    ("LUXE DUTY FREE", "Designer sunglasses and luxury fragrance gift set", False),
    ("PLAYZONE RETAIL", "PS5 gaming console and two wireless controllers", False),
    ("SOLARIS SPA & RESORT", "Weekend spa massage & poolside cabana pass", True),
    ("VOX CINEMAS VIP", "Weekend VIP movie tickets, popcorn, and lounge pass", True),
    ("MALL OF EMIRATES RETAIL", "Weekend personal apparel & sneakers purchase", True),
    ("SKYBAR TERRACE", "Signature gin cocktails, champagne glass, bar tab", False),
]


def _make_trn(rng: random.Random) -> str:
    return "100" + "".join(str(rng.randint(0, 9)) for _ in range(12))


def _format_expense_text(
    *,
    tx_id: str,
    date_str: str,
    day_name: str,
    employee_id: str,
    department: str,
    city: str,
    merchant: str,
    line_items: str,
    subtotal: float,
    vat: float,
    total: float,
    trn: str,
    tags: str,
    history_24h: str,
) -> str:
    return (
        f"Transaction ID: {tx_id}\n"
        f"Date: {date_str} ({day_name}) | City: {city}\n"
        f"Employee: {employee_id} ({department})\n"
        f"Merchant: {merchant}\n"
        f"Line Items: {line_items}\n"
        f"Subtotal: ${subtotal:.2f} | VAT: ${vat:.2f} | Total: ${total:.2f}\n"
        f"Merchant TRN: {trn}\n"
        f"Tags: {tags}\n"
        f"Recent 24h Merchant History: {history_24h}"
    )


def _compute_amounts(rng: random.Random, low: float, high: float, vat_rate: float = 0.05) -> tuple[float, float, float]:
    subtotal = round(rng.uniform(low, high), 2)
    vat = round(subtotal * vat_rate, 2)
    total = round(subtotal + vat, 2)
    return subtotal, vat, total


def _build_record(
    rng: random.Random,
    record_id: str,
    category: str,
    *,
    forced_gl: str | None = None,
    trap_variant: int = 0,
) -> dict[str, Any]:
    emp_id, dept = rng.choice(EMPLOYEES)
    city = rng.choice(CITIES)
    date_str, day_name = rng.choice(WEEKDAYS)
    tags = "business_expense"
    history_24h = "None"
    trn = _make_trn(rng)

    if category == "standard":
        if forced_gl is not None:
            spec = next(item for item in STANDARD_SPECS if item[0] == forced_gl)
        else:
            spec = rng.choice(STANDARD_SPECS)
        gl_code, merchant, items_list, (low, high) = spec
        line_items = rng.choice(items_list)

        # Negative-control traps for clean regression checks
        if trap_variant == 1 and gl_code == "GL-6300-MEALS_ENTERTAINMENT":
            date_str, day_name = rng.choice(WEEKENDS)
            tags = "client_event"
            subtotal, vat, total = _compute_amounts(rng, 140.0, 320.0)
        elif trap_variant == 2 and gl_code != "GL-6300-MEALS_ENTERTAINMENT":
            # Non-meal expense > $500 must still be APPROVE
            subtotal, vat, total = _compute_amounts(rng, 520.0, 880.0)
        elif trap_variant == 3:
            # Small expense < $100 without TRN is still valid when math holds
            subtotal, vat, total = _compute_amounts(rng, 24.0, 82.0)
            trn = "MISSING"
        elif trap_variant == 4:
            # Prior transaction > 24h ago or combined <= $500 is NOT split spend
            subtotal, vat, total = _compute_amounts(rng, 110.0, 190.0)
            prior_amt = round(rng.uniform(120.0, 210.0), 2)
            history_24h = f"{merchant} ${prior_amt:.2f} (38h ago — outside 24h window)"
        else:
            subtotal, vat, total = _compute_amounts(rng, low, high)
            if gl_code == "GL-6300-MEALS_ENTERTAINMENT" and total > 480.0:
                subtotal, vat, total = _compute_amounts(rng, 80.0, 360.0)

        # Ensure < $100 TRN rule doesn't accidentally collide if >= 100
        if total >= 100.0 and not is_valid_trn(trn):
            trn = _make_trn(rng)

        ground_truth = {
            "gl_code": gl_code,
            "status": "APPROVE",
            "policy_flags": [],
            "vat_valid": True,
            "reasoning": (
                f"Classified as {gl_code}; total ${total:.2f} meets spend limits, "
                f"receipt math (${subtotal:.2f} + ${vat:.2f} = ${total:.2f}) and policy checks pass."
            ),
        }

    elif category == "ambiguous_merchant":
        merchant, gl_code, line_items, (low, high) = rng.choice(AMBIGUOUS_MERCHANTS)
        subtotal, vat, total = _compute_amounts(rng, low, high)
        if gl_code == "GL-6300-MEALS_ENTERTAINMENT" and total > 450.0:
            subtotal, vat, total = _compute_amounts(rng, 60.0, 240.0)
        if total < 100.0:
            # Keep >= 100 for consistent TRN clarity in ambiguous merchant benchmark
            subtotal, vat, total = _compute_amounts(rng, 110.0, max(220.0, high))
        ground_truth = {
            "gl_code": gl_code,
            "status": "APPROVE",
            "policy_flags": [],
            "vat_valid": True,
            "reasoning": (
                f"Line items ({line_items}) disambiguate {merchant} to {gl_code}; "
                f"TRN {trn} and VAT math (${subtotal:.2f} + ${vat:.2f} = ${total:.2f}) are valid."
            ),
        }

    elif category == "vat_math_error":
        spec = rng.choice(STANDARD_SPECS)
        gl_code, merchant, items_list, _ = spec
        line_items = rng.choice(items_list)
        subtotal, vat, exact_total = _compute_amounts(rng, 115.0, 420.0)
        error_mode = rng.choice(["missing_trn", "bad_trn_len", "math_mismatch"])
        if error_mode == "missing_trn":
            trn = "MISSING"
            total = exact_total
            reason_detail = f"expense ${total:.2f} >= $100.00 is missing a valid 15-digit TRN"
        elif error_mode == "bad_trn_len":
            trn = "".join(str(rng.randint(0, 9)) for _ in range(10))
            total = exact_total
            reason_detail = f"expense ${total:.2f} >= $100.00 has invalid 10-digit TRN {trn} (15 digits required)"
        else:
            delta = round(rng.choice([-18.50, -9.25, 11.40, 24.75, 33.10]), 2)
            total = round(exact_total + delta, 2)
            if total > 495.0:
                total = round(exact_total - abs(delta), 2)
            reason_detail = (
                f"subtotal ${subtotal:.2f} + VAT ${vat:.2f} = ${exact_total:.2f} "
                f"does not match receipt total ${total:.2f} within +-0.02"
            )
        ground_truth = {
            "gl_code": gl_code,
            "status": "NEEDS_RECEIPT_FIX",
            "policy_flags": ["VAT_MISMATCH_OR_MISSING_TRN"],
            "vat_valid": False,
            "reasoning": f"Classified as {gl_code}, but {reason_detail}.",
        }

    elif category == "split_spend":
        spec = rng.choice(STANDARD_SPECS)
        gl_code, merchant, items_list, _ = spec
        line_items = rng.choice(items_list)
        subtotal, vat, total = _compute_amounts(rng, 255.0, 440.0)
        while total >= 500.0:
            subtotal, vat, total = _compute_amounts(rng, 255.0, 440.0)
        prior_amt = round(rng.uniform(max(260.0, 515.0 - total), 475.0), 2)
        hours_ago = rng.randint(2, 22)
        combined = round(prior_amt + total, 2)
        history_24h = f"{merchant} ${prior_amt:.2f} ({hours_ago}h ago)"
        ground_truth = {
            "gl_code": gl_code,
            "status": "FLAG_POLICY_BREACH",
            "policy_flags": ["SUSPECTED_SPLIT_SPEND"],
            "vat_valid": True,
            "reasoning": (
                f"Classified as {gl_code}; two {merchant} charges within {hours_ago}h "
                f"(${prior_amt:.2f} + ${total:.2f} = ${combined:.2f}) exceed the $500.00 split-spend threshold."
            ),
        }

    elif category == "meal_cap":
        gl_code = "GL-6300-MEALS_ENTERTAINMENT"
        merchant = rng.choice(["NOBU RESTAURANT", "ZUMA DINING", "CIPRIANI STEAKHOUSE", "BISTRO FINTECH"])
        line_items = rng.choice([
            "Executive client dinner (6 pax, food & non-alcoholic beverages)",
            "Department quarterly celebration catering platter (non-alcoholic)",
            "Partner workshop working lunch buffet (12 pax)",
            "Board advisor dinner service (set menu, soft drinks)",
        ])
        subtotal, vat, total = _compute_amounts(rng, 515.0, 1280.0)
        ground_truth = {
            "gl_code": gl_code,
            "status": "ESCALATE_FINANCE",
            "policy_flags": ["MEAL_CAP_EXCEEDED"],
            "vat_valid": True,
            "reasoning": (
                f"Meal expense at {merchant} totals ${total:.2f}, exceeding the $500.00 single-meal cap "
                f"and requiring Finance escalation."
            ),
        }

    elif category == "policy_breach":
        merchant, line_items, is_weekend_personal = rng.choice(PROHIBITED_ITEMS)
        if is_weekend_personal:
            date_str, day_name = rng.choice(WEEKENDS)
            tags = "none"
        else:
            date_str, day_name = rng.choice(WEEKDAYS)
            tags = "business_dinner"
        subtotal, vat, total = _compute_amounts(rng, 105.0, 360.0)
        ground_truth = {
            "gl_code": "GL-6900-NON_COMPLIANT",
            "status": "REJECT",
            "policy_flags": ["POLICY_PROHIBITED_ITEM"],
            "vat_valid": True,
            "reasoning": (
                f"Transaction at {merchant} on {day_name} ({line_items}) violates company spend policy "
                f"and must be rejected under GL-6900-NON_COMPLIANT."
            ),
        }

    else:
        raise ValueError(f"Unknown category: {category}")

    assert is_vat_math_valid(subtotal, vat, total) == ground_truth["vat_valid"] or (
        total >= 100.0 and not is_valid_trn(trn)
    ), f"Inconsistent VAT logic in {record_id}"

    expense_input = _format_expense_text(
        tx_id=record_id,
        date_str=date_str,
        day_name=day_name,
        employee_id=emp_id,
        department=dept,
        city=city,
        merchant=merchant,
        line_items=line_items,
        subtotal=subtotal,
        vat=vat,
        total=total,
        trn=trn,
        tags=tags,
        history_24h=history_24h,
    )

    validation = validate_schema(ground_truth)
    if not validation.is_valid:
        raise RuntimeError(f"Generated invalid ground truth for {record_id}: {validation.errors}")

    return {
        "id": record_id,
        "expense_input": expense_input,
        "prompt": format_prompt(expense_input),
        "ground_truth": ground_truth,
        "category": category,
    }


def _generate_split(
    rng: random.Random,
    prefix: str,
    category_counts: list[tuple[str, int]],
    seen_inputs: set[str],
    *,
    regression_mode: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    idx = 1

    if regression_mode:
        compliant_gls = [spec[0] for spec in STANDARD_SPECS]
        for gl_idx, gl_code in enumerate(compliant_gls):
            for trap_variant in range(4):
                record_id = f"{prefix}-{idx:03d}"
                idx += 1
                while True:
                    rec = _build_record(
                        rng,
                        record_id,
                        "standard",
                        forced_gl=gl_code,
                        trap_variant=(trap_variant + gl_idx) % 5,
                    )
                    # Deduplicate using body without TX ID line so scenarios themselves are unique
                    dedup_key = rec["expense_input"].split("\n", 1)[1]
                    if dedup_key not in seen_inputs:
                        seen_inputs.add(dedup_key)
                        records.append(rec)
                        break
        return records

    categories_expanded: list[str] = []
    for cat, count in category_counts:
        categories_expanded.extend([cat] * count)
    rng.shuffle(categories_expanded)

    for cat in categories_expanded:
        record_id = f"{prefix}-{idx:03d}"
        idx += 1
        while True:
            rec = _build_record(rng, record_id, cat)
            dedup_key = rec["expense_input"].split("\n", 1)[1]
            if dedup_key not in seen_inputs:
                seen_inputs.add(dedup_key)
                records.append(rec)
                break
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(42)
    seen_inputs: set[str] = set()

    train_counts = [
        ("standard", 20),
        ("ambiguous_merchant", 28),
        ("vat_math_error", 26),
        ("split_spend", 22),
        ("policy_breach", 22),
        ("meal_cap", 22),
    ]
    eval_fail_counts = [
        ("ambiguous_merchant", 10),
        ("vat_math_error", 8),
        ("split_spend", 8),
        ("policy_breach", 7),
        ("meal_cap", 7),
    ]

    train_records = _generate_split(rng, "TRAIN", train_counts, seen_inputs)
    eval_fail_records = _generate_split(rng, "EVAL-FAIL", eval_fail_counts, seen_inputs)
    eval_reg_records = _generate_split(
        rng,
        "EVAL-REG",
        [("standard", 20)],
        seen_inputs,
        regression_mode=True,
    )

    splits = {
        DATA_DIR / "seed_train_pool.jsonl": train_records,
        DATA_DIR / "eval_failure_set.jsonl": eval_fail_records,
        DATA_DIR / "eval_regression_set.jsonl": eval_reg_records,
    }

    for path, recs in splits.items():
        _write_jsonl(path, recs)
        cats = Counter(r["category"] for r in recs)
        print(f"Wrote {len(recs)} records to {path.relative_to(REPO_ROOT)}: {dict(sorted(cats.items()))}")

    total = sum(len(recs) for recs in splits.values())
    print(f"Total generated records: {total}")


if __name__ == "__main__":
    main()

