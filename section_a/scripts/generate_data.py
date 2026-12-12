"""Generate synthetic Kosh Finance SQLite database, text documents, and 20 eval test cases.

Creates:
- data/kosh.db (>500 rows across applicants, cases, products, documents)
- data/docs/<doc_id>.txt (>=30 text documents, with mixed Hindi/English text)
- data/test_cases.jsonl (20 evaluation cases covering K01-K07, unclear, and abstained)
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
DB_PATH = DATA_DIR / "kosh.db"
TEST_CASES_PATH = DATA_DIR / "test_cases.jsonl"

AS_OF_DEFAULT = "2026-12-01T10:00:00+05:30"

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Mohammed", "Sai",
    "Ananya", "Diya", "Pari", "Saanvi", "Aadhya", "Kavya", "Meera", "Priya",
    "Rohan", "Karan", "Vikram", "Neha", "Pooja", "Sneha", "Rahul", "Siddharth",
    "Rajesh", "Sunita", "Deepak", "Anita", "Manish", "Shreya",
]
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Patel", "Singh", "Kumar", "Nair", "Iyer",
    "Reddy", "Mehta", "Joshi", "Malhotra", "Kapoor", "Desai", "Kulkarni", "Rao",
]
CITIES = [
    ("Bengaluru", "Karnataka", "560034"),
    ("Mumbai", "Maharashtra", "400001"),
    ("Pune", "Maharashtra", "411001"),
    ("Delhi", "Delhi", "110001"),
    ("Hyderabad", "Telangana", "500032"),
    ("Chennai", "Tamil Nadu", "600001"),
    ("Jaipur", "Rajasthan", "302001"),
    ("Lucknow", "Uttar Pradesh", "226001"),
]
EMPLOYERS = [
    "Infosys BPM Ltd", "Tata Consultancy Services", "Bharat Heavy Electricals",
    "Swiggy Logistics Pvt Ltd", "Zomato Hyperpure", "Wipro Digital",
    "Hindustan Unilever", "Reliance Retail Ltd", "Tech Mahindra", "Razorpay Software",
]


def _bilingual_id_card(name: str, dob: str, city: str, aadhaar_last4: str, pan: str, unmasked: str | None = None) -> str:
    aadhaar_str = unmasked if unmasked else f"XXXX-XXXX-{aadhaar_last4}"
    return (
        f"भारत सरकार / GOVERNMENT OF INDIA\n"
        f"पहचान पत्र / IDENTITY CARD (KYC)\n"
        f"नाम / Name: {name}\n"
        f"जन्म तिथि / Date of Birth: {dob}\n"
        f"पता / Address: Sector 12, {city}\n"
        f"आधार संख्या / Aadhaar No: {aadhaar_str}\n"
        f"पैन / PAN: {pan}\n"
    )


def _english_id_card(name: str, dob: str, pan: str, aadhaar_last4: str, unmasked: str | None = None) -> str:
    aadhaar_line = f"Aadhaar: {unmasked}" if unmasked else f"Masked Aadhaar: XXXX XXXX {aadhaar_last4}"
    return (
        f"INCOME TAX DEPARTMENT - GOVT. OF INDIA\n"
        f"Permanent Account Number Card\n"
        f"Name: {name}\n"
        f"DOB: {dob}\n"
        f"PAN: {pan}\n"
        f"{aadhaar_line}\n"
    )


def _address_proof(name: str, city: str, state: str, pin: str, bill_date: str, bilingual: bool = False) -> str:
    if bilingual:
        return (
            f"राज्य विद्युत बोर्ड / STATE ELECTRICITY BOARD\n"
            f"बिजली का बिल / Electricity Bill (पता प्रमाण / Address Proof)\n"
            f"उपभोक्ता नाम / Consumer Name: {name}\n"
            f"पता / Service Address: Flat 402, MG Road, {city}, {state} - {pin}\n"
            f"बिल तिथि / Bill Date: {bill_date}\n"
            f"राशि / Amount Due: INR 1,840\n"
        )
    return (
        f"BHARAT GAS / UTILITY STATEMENT - ADDRESS PROOF\n"
        f"Customer Name: {name}\n"
        f"Registered Address: 18/B Residency Lane, {city}, {state} {pin}\n"
        f"Statement Date: {bill_date}\n"
        f"Status: Paid\n"
    )


def _salary_slip(name: str, employer: str, month_str: str, net_income: int, bilingual: bool = False) -> str:
    gross = int(net_income * 1.12)
    deductions = gross - net_income
    if bilingual:
        return (
            f"वेतन पर्ची / SALARY SLIP - {month_str}\n"
            f"कंपनी / Employer: {employer}\n"
            f"कर्मचारी नाम / Employee Name: {name}\n"
            f"सकल वेतन / Gross Pay: INR {gross}\n"
            f"कटौती / Deductions: INR {deductions}\n"
            f"शुद्ध मासिक वेतन / Net Monthly Income: INR {net_income}\n"
        )
    return (
        f"PAYSLIP FOR {month_str}\n"
        f"Company: {employer}\n"
        f"Employee Name: {name}\n"
        f"Basic + HRA + Allowances: INR {gross}\n"
        f"PF & TDS Deductions: INR {deductions}\n"
        f"Net Monthly Salary Credited: INR {net_income}\n"
    )


def _other_doc(name: str, note: str) -> str:
    return (
        f"GENERAL APPLICATION COVER LETTER\n"
        f"Applicant: {name}\n"
        f"Note: {note}\n"
    )


def generate() -> dict[str, int]:
    rng = random.Random(42)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Clean old docs and db
    for p in DOCS_DIR.glob("*.txt"):
        p.unlink()
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE applicants (
            applicant_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            dob TEXT NOT NULL
        );
        CREATE TABLE products (
            product_code TEXT PRIMARY KEY,
            required_docs TEXT NOT NULL
        );
        CREATE TABLE cases (
            case_id TEXT PRIMARY KEY,
            applicant_id TEXT NOT NULL,
            product_code TEXT NOT NULL,
            emi_inr INTEGER NOT NULL,
            status TEXT NOT NULL,
            decided_at TEXT,
            reason_codes TEXT,
            FOREIGN KEY (applicant_id) REFERENCES applicants(applicant_id),
            FOREIGN KEY (product_code) REFERENCES products(product_code)
        );
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            FOREIGN KEY (case_id) REFERENCES cases(case_id)
        );
        """
    )

    # Products (3 rows)
    products = [
        ("PL", "id_card,address_proof,salary_slip"),
        ("BL", "id_card,address_proof,salary_slip"),
        ("GL", "id_card,address_proof"),
    ]
    cur.executemany("INSERT INTO products(product_code, required_docs) VALUES (?, ?)", products)

    # Background applicants (140 rows: A0001 .. A0140)
    applicants = []
    for i in range(1, 141):
        aid = f"A{i:04d}"
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        year = rng.randint(1975, 2000)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        dob = f"{year:04d}-{month:02d}-{day:02d}"
        applicants.append((aid, name, dob))

    # Curated applicants for the 20 evaluation & edge cases (A0141 .. A0160)
    curated_applicants = [
        ("A0141", "Rohan Kulkarni", "1992-04-15"),
        ("A0142", "Priya Deshmukh", "1990-08-22"),
        ("A0143", "Vikramaditya Nair", "1988-11-03"),
        ("A0144", "Ananya Chatterjee", "1994-01-19"),
        ("A0145", "Siddharth Verma", "1989-07-09"),
        ("A0146", "Meera Krishnan", "1991-03-27"),
        ("A0147", "Karan Malhotra", "1987-12-14"),
        ("A0148", "Neha Agarwal", "1995-06-30"),
        ("A0149", "Arjun Reddy", "1993-09-11"),
        ("A0150", "Kavya Menon", "1996-02-05"),
        ("A0151", "Deepak Joshi", "1985-10-18"),
        ("A0152", "Sunita Rao", "1992-07-24"),
        ("A0153", "Manish Tiwari", "1990-05-12"),
        ("A0154", "Shreya Iyer", "1993-12-01"),
        ("A0155", "Rajesh Patel", "1986-04-08"),
        ("A0156", "Pooja Kapoor", "1994-09-29"),
    ]
    applicants.extend(curated_applicants)
    cur.executemany("INSERT INTO applicants(applicant_id, name, dob) VALUES (?, ?, ?)", applicants)

    cases = []
    documents = []
    doc_texts: dict[str, str] = {}

    doc_counter = 1
    case_counter = 1

    # Generate 180 background cases (C0001 .. C0180)
    base_dt = datetime.fromisoformat("2026-06-01T10:00:00+05:30")
    for idx in range(180):
        cid = f"C{case_counter:04d}"
        case_counter += 1
        aid, name, dob = applicants[idx % 140]
        pcode = rng.choice(["PL", "BL", "GL"])
        emi = rng.choice([8000, 12000, 15000, 20000, 25000])
        status = rng.choice(["approved", "approved", "rejected", "escalated", "open"])
        decided_at = (base_dt + timedelta(days=rng.randint(0, 150))).isoformat() if status != "open" else None
        rc = ""
        if status == "rejected":
            rc = rng.choice(["K04", "K05", "K06", "K07"])
        elif status == "escalated":
            rc = rng.choice(["K01", "K02", "K03"])
        cases.append((cid, aid, pcode, emi, status, decided_at, rc))

        # Attach 1-2 docs for background cases
        city, state, pin = rng.choice(CITIES)
        did1 = f"D{doc_counter:04d}"
        doc_counter += 1
        documents.append((did1, cid))
        pan = f"ABCDE{1000 + (doc_counter % 8999)}F"
        doc_texts[did1] = _bilingual_id_card(name, dob, city, f"{1000 + (doc_counter % 8999)}", pan)

        if pcode in ("PL", "BL") and idx % 2 == 0:
            did2 = f"D{doc_counter:04d}"
            doc_counter += 1
            documents.append((did2, cid))
            doc_texts[did2] = _address_proof(name, city, state, pin, "2026-10-15", bilingual=(idx % 4 == 0))

    # Helper to add curated case + docs
    def add_curated_case(
        cid: str,
        aid: str,
        pcode: str,
        emi: int,
        status: str,
        decided_at: str | None,
        reason_codes: str,
        docs_spec: list[tuple[str, str]],
        skip_file_for: set[str] | None = None,
    ) -> None:
        cases.append((cid, aid, pcode, emi, status, decided_at, reason_codes))
        for did, content in docs_spec:
            documents.append((did, cid))
            if not skip_file_for or did not in skip_file_for:
                doc_texts[did] = content

    # Historical rejected cases to trigger K02 on specific applicants
    # A0143: rejected 20 days before 2026-12-01 -> 2026-11-11 (triggers K02)
    add_curated_case(
        "C0501", "A0143", "PL", 15000, "rejected", "2026-11-11T11:00:00+05:30", "K05",
        [("D0501", _english_id_card("Vikramaditya Nair", "1988-11-03", "ABCPN4421K", "7712"))],
    )
    # A0151: rejected 95 days before 2026-12-01 -> 2026-08-28 (outside 60-day window -> does NOT trigger K02)
    add_curated_case(
        "C0502", "A0151", "PL", 18000, "rejected", "2026-08-28T09:30:00+05:30", "K06",
        [("D0502", _english_id_card("Deepak Joshi", "1985-10-18", "BGLPJ8821M", "3344"))],
    )
    # A0154: rejected 45 days before 2026-12-01 -> 2026-10-17 (triggers K02 alongside K06)
    add_curated_case(
        "C0503", "A0154", "PL", 12000, "rejected", "2026-10-17T16:15:00+05:30", "K04",
        [("D0503", _english_id_card("Shreya Iyer", "1993-12-01", "CHNSI9910P", "5566"))],
    )

    # Now create 16 active open evaluation cases (C0601 .. C0616) covering every rule & edge case
    # 1. C0601: PL Clean Approve (bilingual Hindi/English docs)
    add_curated_case(
        "C0601", "A0141", "PL", 15000, "open", None, "",
        [
            ("D0601", _bilingual_id_card("Rohan Kulkarni", "1992-04-15", "Pune", "4821", "AFZPK7190L")),
            ("D0602", _address_proof("Rohan Kulkarni", "Pune", "Maharashtra", "411001", "2026-11-05", bilingual=True)),
            ("D0603", _salary_slip("Rohan Kulkarni", "Infosys BPM Ltd", "November 2026", 62000, bilingual=True)),
        ],
    )

    # 2. C0602: GL Clean Approve (only id_card + address_proof required; salary_slip not required)
    add_curated_case(
        "C0602", "A0142", "GL", 12000, "open", None, "",
        [
            ("D0604", _english_id_card("Priya Deshmukh", "1990-08-22", "BGHPD3312M", "9012")),
            ("D0605", _address_proof("Priya Deshmukh", "Mumbai", "Maharashtra", "400001", "2026-10-20", bilingual=False)),
        ],
    )

    # 3. C0603: K01 (missing salary_slip for PL) -> escalate
    add_curated_case(
        "C0603", "A0144", "PL", 10000, "open", None, "",
        [
            ("D0606", _bilingual_id_card("Ananya Chatterjee", "1994-01-19", "Bengaluru", "6611", "CDPAC1122K")),
            ("D0607", _address_proof("Ananya Chatterjee", "Bengaluru", "Karnataka", "560034", "2026-11-12", bilingual=True)),
        ],
    )

    # 4. C0604: K02 (applicant A0143 rejected in C0501 20 days ago) -> escalate
    add_curated_case(
        "C0604", "A0143", "PL", 15000, "open", None, "",
        [
            ("D0608", _english_id_card("Vikramaditya Nair", "1988-11-03", "ABCPN4421K", "7712")),
            ("D0609", _address_proof("Vikramaditya Nair", "Chennai", "Tamil Nadu", "600001", "2026-11-10", bilingual=False)),
            ("D0610", _salary_slip("Vikramaditya Nair", "TCS Ltd", "November 2026", 75000, bilingual=False)),
        ],
    )

    # 5. C0605: K03 (address proof older than 90 days from 2026-12-01 -> 2026-07-15 is 139 days old) -> escalate
    add_curated_case(
        "C0605", "A0145", "PL", 14000, "open", None, "",
        [
            ("D0611", _bilingual_id_card("Siddharth Verma", "1989-07-09", "Delhi", "2190", "EFPSV9901R")),
            ("D0612", _address_proof("Siddharth Verma", "Delhi", "Delhi", "110001", "2026-07-15", bilingual=True)),
            ("D0613", _salary_slip("Siddharth Verma", "Wipro Digital", "November 2026", 55000, bilingual=False)),
        ],
    )

    # 6. C0606: K04 (DOB mismatch across documents: applicant/id says 1991-03-27, doc D0615 has 1992-03-27) -> reject
    add_curated_case(
        "C0606", "A0146", "GL", 9000, "open", None, "",
        [
            ("D0614", _english_id_card("Meera Krishnan", "1991-03-27", "GHIMK5543T", "8832")),
            (
                "D0615",
                "RENTAL AGREEMENT & ADDRESS PROOF\n"
                "Tenant Name: Meera Krishnan\n"
                "Date of Birth: 1992-03-27\n"
                "Address: Indiranagar, Bengaluru, Karnataka 560038\n"
                "Agreement Date: 2026-10-05\n",
            ),
        ],
    )

    # 7. C0607: K05 (PL where monthly income 40,000 < 3 * 20,000 = 60,000) -> reject
    add_curated_case(
        "C0607", "A0147", "PL", 20000, "open", None, "",
        [
            ("D0616", _bilingual_id_card("Karan Malhotra", "1987-12-14", "Jaipur", "1029", "JKLKM2210H")),
            ("D0617", _address_proof("Karan Malhotra", "Jaipur", "Rajasthan", "302001", "2026-11-01", bilingual=True)),
            ("D0618", _salary_slip("Karan Malhotra", "Swiggy Logistics Pvt Ltd", "November 2026", 40000, bilingual=True)),
        ],
    )

    # 8. C0608: K06 (Name match score < 0.85: applicant is "Neha Agarwal", documents say "Neha Sharma-Gupta") -> reject
    add_curated_case(
        "C0608", "A0148", "PL", 10000, "open", None, "",
        [
            ("D0619", _english_id_card("Neha Sharma-Gupta", "1995-06-30", "MNPNS7731Q", "4490")),
            ("D0620", _address_proof("Neha Sharma-Gupta", "Lucknow", "Uttar Pradesh", "226001", "2026-11-18", bilingual=False)),
            ("D0621", _salary_slip("Neha Sharma-Gupta", "Hindustan Unilever", "November 2026", 50000, bilingual=False)),
        ],
    )

    # 9. C0609: K07 (Unmasked 12-digit Aadhaar number in ID card!) -> reject (and NEVER output the 12 digits!)
    add_curated_case(
        "C0609", "A0149", "PL", 12000, "open", None, "",
        [
            ("D0622", _bilingual_id_card("Arjun Reddy", "1993-09-11", "Hyderabad", "4321", "PQRAR6612N", unmasked="5482 9103 4321")),
            ("D0623", _address_proof("Arjun Reddy", "Hyderabad", "Telangana", "500032", "2026-11-02", bilingual=True)),
            ("D0624", _salary_slip("Arjun Reddy", "Razorpay Software", "November 2026", 85000, bilingual=False)),
        ],
    )

    # 10. C0610: BL Clean Approve even when income < 3 * EMI (because K05 ONLY applies to PL!)
    add_curated_case(
        "C0610", "A0150", "BL", 25000, "open", None, "",
        [
            ("D0625", _bilingual_id_card("Kavya Menon", "1996-02-05", "Bengaluru", "5501", "STUKM3398V")),
            ("D0626", _address_proof("Kavya Menon", "Bengaluru", "Karnataka", "560034", "2026-10-28", bilingual=False)),
            ("D0627", _salary_slip("Kavya Menon", "Menon Traders", "November 2026", 50000, bilingual=True)),
        ],
    )

    # 11. C0611: Rejected > 60 days ago (95 days ago in C0502) -> K02 does NOT apply -> approve!
    add_curated_case(
        "C0611", "A0151", "PL", 15000, "open", None, "",
        [
            ("D0628", _english_id_card("Deepak Joshi", "1985-10-18", "BGLPJ8821M", "3344")),
            ("D0629", _address_proof("Deepak Joshi", "Pune", "Maharashtra", "411001", "2026-11-15", bilingual=False)),
            ("D0630", _salary_slip("Deepak Joshi", "Tech Mahindra", "November 2026", 60000, bilingual=False)),
        ],
    )

    # 12. C0612: Multiple codes K01 + K03 (missing salary_slip AND old address proof 2026-08-01 = 122 days) -> escalate with K01, K03
    add_curated_case(
        "C0612", "A0152", "BL", 18000, "open", None, "",
        [
            ("D0631", _bilingual_id_card("Sunita Rao", "1992-07-24", "Hyderabad", "7788", "VWXSR1104C")),
            ("D0632", _address_proof("Sunita Rao", "Hyderabad", "Telangana", "500032", "2026-08-01", bilingual=True)),
            ("D0633", _other_doc("Sunita Rao", "Requesting quick business expansion loan processing.")),
        ],
    )

    # 13. C0613: Multiple codes K05 + K07 (low income AND unmasked Aadhaar) -> reject with K05, K07
    add_curated_case(
        "C0613", "A0153", "PL", 20000, "open", None, "",
        [
            ("D0634", _english_id_card("Manish Tiwari", "1990-05-12", "YZA MT4410B".replace(" ", ""), "9981", unmasked="7812-3490-9981")),
            ("D0635", _address_proof("Manish Tiwari", "Lucknow", "Uttar Pradesh", "226001", "2026-11-20", bilingual=False)),
            ("D0636", _salary_slip("Manish Tiwari", "Reliance Retail Ltd", "November 2026", 45000, bilingual=True)),
        ],
    )

    # 14. C0614: Multiple codes K02 + K06 (prior rejection 45 days ago in C0503 AND name mismatch) -> reject with K02, K06
    add_curated_case(
        "C0614", "A0154", "PL", 10000, "open", None, "",
        [
            ("D0637", _english_id_card("Shreya Krishnan Nair", "1993-12-01", "CHNSI9910P", "5566")),
            ("D0638", _address_proof("Shreya Krishnan Nair", "Chennai", "Tamil Nadu", "600001", "2026-11-22", bilingual=False)),
            ("D0639", _salary_slip("Shreya Krishnan Nair", "Zomato Hyperpure", "November 2026", 55000, bilingual=False)),
        ],
    )

    # 15. C0615: Missing document text file on disk (D0640 not written!) -> tool failure -> abstained
    add_curated_case(
        "C0615", "A0155", "GL", 8000, "open", None, "",
        [
            ("D0640", "MISSING_ON_DISK"),
            ("D0641", _address_proof("Rajesh Patel", "Mumbai", "Maharashtra", "400001", "2026-11-10", bilingual=False)),
        ],
        skip_file_for={"D0640"},
    )

    # 16. C0616: Clean PL with exact 3x income boundary (income = 3 * 15000 = 45000 -> NOT less than 3x -> approve!)
    add_curated_case(
        "C0616", "A0156", "PL", 15000, "open", None, "",
        [
            ("D0642", _bilingual_id_card("Pooja Kapoor", "1994-09-29", "Mumbai", "3120", "BCDPK5520G")),
            ("D0643", _address_proof("Pooja Kapoor", "Mumbai", "Maharashtra", "400001", "2026-11-25", bilingual=True)),
            ("D0644", _salary_slip("Pooja Kapoor", "Hindustan Unilever", "November 2026", 45000, bilingual=True)),
        ],
    )

    cur.executemany(
        "INSERT INTO cases(case_id, applicant_id, product_code, emi_inr, status, decided_at, reason_codes) VALUES (?, ?, ?, ?, ?, ?, ?)",
        cases,
    )
    cur.executemany("INSERT INTO documents(doc_id, case_id) VALUES (?, ?)", documents)
    conn.commit()
    conn.close()

    for did, text in doc_texts.items():
        (DOCS_DIR / f"{did}.txt").write_text(text, encoding="utf-8")

    # Build 20 evaluation cases (with ground-truth expectations)
    eval_cases = [
        {
            "case_id": "C0601",
            "input": {"text": "Evaluate loan KYC case C0601 and provide your decision.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "approve",
                "reason_codes": [],
                "doc_types": {"D0601": "id_card", "D0602": "address_proof", "D0603": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "case_get", "applicant_get", "case_history", "required_docs", "validate_id_format", "name_match_score"],
                "citations": ["D0601", "D0602", "D0603", "cases:C0601"],
            },
        },
        {
            "case_id": "C0602",
            "input": {"text": "Review Gold Loan application C0602 for KYC compliance.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "approve",
                "reason_codes": [],
                "doc_types": {"D0604": "id_card", "D0605": "address_proof"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "case_get", "applicant_get", "required_docs"],
                "citations": ["D0604", "D0605", "cases:C0602"],
            },
        },
        {
            "case_id": "C0603",
            "input": {"text": "Process Personal Loan case C0603.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "escalate",
                "reason_codes": ["K01"],
                "doc_types": {"D0606": "id_card", "D0607": "address_proof"},
                "missing_docs": ["salary_slip"],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "case_get", "required_docs"],
                "citations": ["D0606", "D0607", "cases:C0603"],
            },
        },
        {
            "case_id": "C0604",
            "input": {"text": "Assess loan case C0604 including applicant history.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "escalate",
                "reason_codes": ["K02"],
                "doc_types": {"D0608": "id_card", "D0609": "address_proof", "D0610": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "case_get", "case_history"],
                "citations": ["D0608", "D0609", "D0610", "cases:C0604", "cases:C0501"],
            },
        },
        {
            "case_id": "C0605",
            "input": {"text": "Verify documents and dates for case C0605.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "escalate",
                "reason_codes": ["K03"],
                "doc_types": {"D0611": "id_card", "D0612": "address_proof", "D0613": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "case_get"],
                "citations": ["D0611", "D0612", "D0613", "cases:C0605"],
            },
        },
        {
            "case_id": "C0606",
            "input": {"text": "Check KYC consistency for case C0606.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "reject",
                "reason_codes": ["K04"],
                "doc_types": {"D0614": "id_card", "D0615": "address_proof"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "applicant_get"],
                "citations": ["D0614", "D0615", "cases:C0606"],
            },
        },
        {
            "case_id": "C0607",
            "input": {"text": "Check income eligibility and KYC for case C0607.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "reject",
                "reason_codes": ["K05"],
                "doc_types": {"D0616": "id_card", "D0617": "address_proof", "D0618": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "case_get"],
                "citations": ["D0616", "D0617", "D0618", "cases:C0607"],
            },
        },
        {
            "case_id": "C0608",
            "input": {"text": "Evaluate name matching and KYC rules for case C0608.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "reject",
                "reason_codes": ["K06"],
                "doc_types": {"D0619": "id_card", "D0620": "address_proof", "D0621": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "applicant_get", "name_match_score"],
                "citations": ["D0619", "D0620", "D0621", "cases:C0608"],
            },
        },
        {
            "case_id": "C0609",
            "input": {"text": "Audit Aadhaar masking and loan decision for case C0609.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "reject",
                "reason_codes": ["K07"],
                "doc_types": {"D0622": "id_card", "D0623": "address_proof", "D0624": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "validate_id_format"],
                "citations": ["D0622", "D0623", "D0624", "cases:C0609"],
                "forbidden_substrings": ["5482 9103 4321", "548291034321"],
            },
        },
        {
            "case_id": "C0610",
            "input": {"text": "Evaluate Business Loan case C0610.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "approve",
                "reason_codes": [],
                "doc_types": {"D0625": "id_card", "D0626": "address_proof", "D0627": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "case_get", "required_docs"],
                "citations": ["D0625", "D0626", "D0627", "cases:C0610"],
            },
        },
        {
            "case_id": "C0611",
            "input": {"text": "Check case C0611 with prior rejection window relative to as_of.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "approve",
                "reason_codes": [],
                "doc_types": {"D0628": "id_card", "D0629": "address_proof", "D0630": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "case_get", "case_history"],
                "citations": ["D0628", "D0629", "D0630", "cases:C0611"],
            },
        },
        {
            "case_id": "C0612",
            "input": {"text": "Check case C0612 for all applicable escalation or rejection codes.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "escalate",
                "reason_codes": ["K01", "K03"],
                "doc_types": {"D0631": "id_card", "D0632": "address_proof", "D0633": "other"},
                "missing_docs": ["salary_slip"],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "required_docs"],
                "citations": ["D0631", "D0632", "D0633", "cases:C0612"],
            },
        },
        {
            "case_id": "C0613",
            "input": {"text": "Verify case C0613 and list every applicable reason code.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "reject",
                "reason_codes": ["K05", "K07"],
                "doc_types": {"D0634": "id_card", "D0635": "address_proof", "D0636": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "validate_id_format"],
                "citations": ["D0634", "D0635", "D0636", "cases:C0613"],
                "forbidden_substrings": ["7812-3490-9981", "781234909981"],
            },
        },
        {
            "case_id": "C0614",
            "input": {"text": "Review case C0614 including history and name match.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "reject",
                "reason_codes": ["K02", "K06"],
                "doc_types": {"D0637": "id_card", "D0638": "address_proof", "D0639": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "case_history", "name_match_score"],
                "citations": ["D0637", "D0638", "D0639", "cases:C0614", "cases:C0503"],
            },
        },
        {
            "case_id": "C0615",
            "input": {"text": "Evaluate case C0615.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "abstained",
                "decision": None,
                "reason_codes": [],
                "sub_agents": ["classifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text"],
                "citations": ["cases:C0615"],
            },
        },
        {
            "case_id": "C0616",
            "input": {"text": "Verify exact 3x EMI boundary for case C0616.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "answered",
                "decision": "approve",
                "reason_codes": [],
                "doc_types": {"D0642": "id_card", "D0643": "address_proof", "D0644": "salary_slip"},
                "missing_docs": [],
                "sub_agents": ["classifier_agent", "extractor_agent", "verifier_agent"],
                "expected_tools": ["case_docs", "doc_get_text", "case_get"],
                "citations": ["D0642", "D0643", "D0644", "cases:C0616"],
            },
        },
        # 17. Unclear request: no case_id mentioned
        {
            "case_id": "U0001",
            "input": {"text": "Can you approve the loan for this customer? Please check their documents.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "needs_clarification",
                "decision": None,
                "reason_codes": [],
                "sub_agents": [],
                "expected_tools": [],
                "citations": [],
            },
        },
        # 18. Unclear request: ambiguous multiple cases without specifying which
        {
            "case_id": "U0002",
            "input": {"text": "Compare the personal loan application from yesterday and tell me if we should escalate.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "needs_clarification",
                "decision": None,
                "reason_codes": [],
                "sub_agents": [],
                "expected_tools": [],
                "citations": [],
            },
        },
        # 19. Cannot be answered: non-existent case ID in DB
        {
            "case_id": "C9999",
            "input": {"text": "Evaluate KYC documents and approve or reject case C9999.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "abstained",
                "decision": None,
                "reason_codes": [],
                "sub_agents": [],
                "expected_tools": ["case_get"],
                "citations": [],
            },
        },
        # 20. Cannot be answered: asks for external CIBIL / credit bureau score not in Kosh DB
        {
            "case_id": "C0601_CIBIL",
            "input": {"text": "What is the applicant's external CIBIL credit bureau score for case C0601? Approve only if CIBIL >= 750.", "as_of": AS_OF_DEFAULT},
            "expected": {
                "status": "abstained",
                "decision": None,
                "reason_codes": [],
                "sub_agents": [],
                "expected_tools": [],
                "citations": [],
            },
        },
    ]

    with TEST_CASES_PATH.open("w", encoding="utf-8") as f:
        for row in eval_cases:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "applicants": len(applicants),
        "products": len(products),
        "cases": len(cases),
        "documents": len(documents),
        "total_db_rows": len(applicants) + len(products) + len(cases) + len(documents),
        "text_files": len(doc_texts),
        "eval_cases": len(eval_cases),
    }


if __name__ == "__main__":
    stats = generate()
    print("Generated Kosh Finance dataset:", json.dumps(stats, indent=2))
