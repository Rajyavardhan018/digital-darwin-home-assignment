"""Generate synthetic Indian job-post normalisation dataset (train=1500, val=200, test=200).

Each row: {"id": "...", "input": "<80-200 word Indian job post>", "output": {...}}
Output schema:
- role_category: software_engineering | data_ai | product | design | sales | marketing | operations | finance_hr
- work_mode: onsite | hybrid | remote | null
- company: str | null
- location: str | null
- min_experience_years: float | int | null
- salary_lpa_max: float | int | null
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ROLE_SPECS: dict[str, list[dict[str, Any]]] = {
    "software_engineering": [
        {
            "titles": ["Backend Engineer", "Senior Python Developer", "Full Stack Engineer (React + Node)", "Go Microservices Developer", "Java Spring Boot Engineer", "Platform & DevOps Engineer", "Android Kotlin Developer"],
            "skills": ["Python, FastAPI, PostgreSQL, Redis, Docker", "React, TypeScript, Node.js, GraphQL, AWS", "Go, gRPC, Kafka, Kubernetes, Terraform", "Java 17, Spring Boot, MySQL, Microservices", "Kotlin, Jetpack Compose, REST APIs, CI/CD"],
            "tasks": [
                "build high-throughput payment and ledger APIs",
                "optimize database queries and scale microservices for peak traffic",
                "own end-to-end feature delivery from system design to production monitoring",
                "reduce API p99 latency and improve automated test coverage",
            ],
        },
    ],
    "data_ai": [
        {
            "titles": ["Machine Learning Engineer", "Data Scientist", "GenAI / LLM Engineer", "Analytics & BI Engineer", "Data Platform Engineer (Spark)", "NLP Applied Scientist"],
            "skills": ["PyTorch, Transformers, LoRA, vLLM, Python", "SQL, dbt, Snowflake, Airflow, PySpark", "scikit-learn, XGBoost, Feature Stores, MLflow", "RAG pipelines, embeddings, LangGraph, FastAPI"],
            "tasks": [
                "train and deploy ranking and fraud-detection models in production",
                "build Hindi-English NLP evaluation pipelines and fine-tune small language models",
                "design clean ETL pipelines and self-serve analytics dashboards",
                "improve model precision while keeping inference latency low",
            ],
        },
    ],
    "product": [
        {
            "titles": ["Product Manager", "Associate Product Manager", "Senior Product Manager (Fintech)", "Technical Product Manager", "Growth Product Manager"],
            "skills": ["PRDs, SQL funnel analysis, A/B testing, Figma wireframes", "user research, roadmap prioritization, Mixpanel, Jira", "UPI/payments flows, KYC onboarding, stakeholder alignment"],
            "tasks": [
                "define quarterly product roadmaps and ship onboarding improvements",
                "work closely with engineering and design to lift conversion metrics",
                "run customer discovery interviews across Tier-1 and Tier-2 cities",
                "own activation, retention funnels, and experiment rollouts",
            ],
        },
    ],
    "design": [
        {
            "titles": ["UI/UX Designer", "Product Designer", "Senior UX Researcher", "Visual & Brand Designer", "Design Systems Designer"],
            "skills": ["Figma, prototyping, design systems, usability testing", "wireframing, user flows, mobile-first Android patterns", "illustrations, motion graphics, typography, Adobe CC"],
            "tasks": [
                "craft intuitive mobile experiences for vernacular Indian users",
                "maintain our Figma component library and run weekly usability sessions",
                "redesign checkout and KYC journeys to reduce drop-offs",
                "collaborate with PMs on clean, accessible UI specifications",
            ],
        },
    ],
    "sales": [
        {
            "titles": ["B2B Enterprise Sales Manager", "Inside Sales Specialist", "Key Account Executive", "Business Development Manager", "Regional Sales Lead"],
            "skills": ["B2B SaaS outbound, Salesforce CRM, enterprise negotiation", "pipeline generation, cold outreach, quota attainment, demos", "channel partnerships, SMB onboarding, client retention"],
            "tasks": [
                "drive net-new ARR by closing mid-market and enterprise accounts",
                "manage full-cycle demos, proposals, and contract renewals",
                "build relationships with CXOs and procurement teams across India",
                "exceed monthly revenue targets and maintain accurate CRM hygiene",
            ],
        },
    ],
    "marketing": [
        {
            "titles": ["Performance Marketing Manager", "Growth & SEO Lead", "Content & Brand Marketer", "Social Media & Influencer Lead", "Product Marketing Manager"],
            "skills": ["Meta Ads, Google Ads, ROAS optimization, GA4", "SEO, content strategy, CRM lifecycle campaigns, CleverTap", "B2B positioning, launch playbooks, creator partnerships"],
            "tasks": [
                "scale paid acquisition campaigns while keeping CAC under control",
                "launch Hindi and English content campaigns across YouTube and Instagram",
                "run lifecycle retention journeys via WhatsApp, email, and push",
                "own organic search growth and monthly campaign attribution reporting",
            ],
        },
    ],
    "operations": [
        {
            "titles": ["Supply Chain Operations Manager", "City Operations Lead", "Logistics & Fleet Manager", "Customer Operations Specialist", "Program Operations Manager"],
            "skills": ["SOP design, Excel/SQL reporting, vendor SLA management", "last-mile delivery planning, warehouse TAT, inventory audits", "escalation handling, shift rostering, process automation"],
            "tasks": [
                "optimize daily dispatch turnaround times across dark stores",
                "manage vendor SLAs, quality audits, and cost per shipment",
                "coordinate ground teams to keep fulfillment SLA above 98%",
                "track operational KPIs and automate repetitive reporting workflows",
            ],
        },
    ],
    "finance_hr": [
        {
            "titles": ["Senior Financial Analyst (FP&A)", "Chartered Accountant / Finance Controller", "Talent Acquisition Lead", "HR Business Partner (HRBP)", "Payroll & Compliance Manager"],
            "skills": ["GST, TDS, MIS reporting, Tally/Zoho Books, Excel modeling", "tech recruiting, sourcing, offer negotiation, ATS management", "statutory compliance, PF/ESIC, employee relations, onboarding"],
            "tasks": [
                "own monthly book closure, GST filings, and variance analysis",
                "partner with engineering leaders to close critical hiring pipelines",
                "prepare board MIS packs, cash-flow forecasts, and audit schedules",
                "streamline employee onboarding, payroll accuracy, and policy compliance",
            ],
        },
    ],
}

COMPANIES = [
    "FinSetu Technologies", "ZestPay India", "KiranCart Retail", "Nirmaan Cloud Labs",
    "VayuMobility", "SwasthyaHealth Tech", "ChaiCode Systems", "BazaarLink Commerce",
    "DhruvAI Analytics", "PayKaro Fintech", "UdaanForge Pvt Ltd", "Sankalp Logistics",
    "MeghaStack Software", "NayaNivesh Wealth", "Talaash Media", "Pragati EdTech",
    "AetherGrid Energy", "DesiDine Foods", "KavachSec Systems", "SaralOps Solutions",
    "VerveCraft Studio", "MetroPulse Mobility", "GyanSetu Learning", "RupyaFlow Finance",
]

CITIES = [
    "Bengaluru", "Mumbai", "Hyderabad", "Pune", "Gurugram",
    "Noida", "Delhi", "Chennai", "Ahmedabad", "Jaipur", "Kochi", "Indore",
]

HINGLISH_OPENERS = [
    "Namaste folks! Hum log ek enthusiastic {title} dhoondh rahe hain",
    "Hiring alert! We are looking for a sharp {title} to join our fast-growing team",
    "Urgent requirement hai for a hands-on {title} who loves solving real India-scale problems",
    "We are expanding our core team and hiring a {title}",
    "Aap agar passionate ho toh yeh {title} role aapke liye best ho sakta hai",
    "Looking for a reliable and proactive {title} to take ownership from day one",
]

HINGLISH_CULTURE = [
    "Team ka mahol kaafi chill aur collaborative hai, bina unnecessary bureaucracy ke.",
    "Startup pace hai toh ownership aur speed dono chahiye, lekin learning curve zabardast rahegi.",
    "Fast-moving product org hai jahan aapka kaam directly lakhon users tak pahunchega.",
    "Hum log clean execution aur transparent feedback ko value karte hain.",
    "Interview process simple aur crisp hai—sirf 2 practical rounds aur ek culture chat.",
    "Growth opportunities solid hain aur achhe performers ko jaldi leadership scope milta hai.",
]

HINGLISH_PERKS = [
    "Health insurance for family, flexible leaves, aur macOS/Linux workstation milega.",
    "Jaldi join karne walon ko priority milegi; immediate ya 30-day notice period chalega.",
    "Structured mentorship, annual learning budget, aur performance bonus included hai.",
    "Friendly peers, zero micromanagement, aur har quarter team offsites hote hain.",
    "Transparent appraisal cycle hai aur impactful projects pe kaam karne ka poora mauka milega.",
]

WORK_MODE_PHRASES = {
    "onsite": [
        "Yeh pure onsite role hai, aapko hafte ke 5 din office se kaam karna hoga.",
        "Work mode is strictly onsite (5 days from office).",
        "Full-time in-office role rahega; office aake team ke saath kaam karna zaroori hai.",
    ],
    "hybrid": [
        "Work mode hybrid rahega—3 din office aur 2 din ghar se kaam.",
        "We follow a flexible hybrid setup (3 days in office, 2 days WFH).",
        "Role hybrid hai, hafte mein kuch din office aana hoga baaki remote.",
    ],
    "remote": [
        "Completely remote position hai, aap India mein kahin se bhi kaam kar sakte ho.",
        "This is a 100% remote (work from home) opportunity.",
        "Full remote flexibility milegi—office aane ki zaroorat nahi hai.",
    ],
}


def _fmt_num(val: float) -> int | float:
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 1)


def _generate_one(idx: int, split_prefix: str, rng: random.Random) -> dict[str, Any]:
    categories = list(ROLE_SPECS.keys())
    role_cat = categories[idx % len(categories)]
    spec = rng.choice(ROLE_SPECS[role_cat])
    title = rng.choice(spec["titles"])
    skills = rng.choice(spec["skills"])
    task1, task2 = rng.sample(spec["tasks"], 2)

    # Decide nulls carefully so dataset reflects realistic missing fields
    include_company = rng.random() > 0.14
    company = rng.choice(COMPANIES) if include_company else None

    include_mode = rng.random() > 0.10
    work_mode = rng.choice(["onsite", "hybrid", "remote"]) if include_mode else None

    # If remote, sometimes city is null, sometimes base city is mentioned
    if work_mode == "remote":
        include_city = rng.random() > 0.65
    else:
        include_city = rng.random() > 0.12
    location = rng.choice(CITIES) if include_city else None

    include_exp = rng.random() > 0.15
    if include_exp:
        exp_val = rng.choice([0, 1, 1.5, 2, 3, 4, 5, 6, 7, 8])
        min_exp: int | float | None = _fmt_num(exp_val)
    else:
        min_exp = None

    include_sal = rng.random() > 0.18
    if include_sal:
        sal_max_raw = rng.choice([6, 8, 9.5, 10, 12, 14, 15, 16.5, 18, 20, 22, 24, 28, 32, 36, 42])
        sal_min_raw = max(3, sal_max_raw - rng.choice([2, 3, 4, 5, 6]))
        sal_max: int | float | None = _fmt_num(sal_max_raw)
        sal_min = _fmt_num(sal_min_raw)
    else:
        sal_max = None
        sal_min = None

    # Construct natural 80-200 word post containing ONLY the selected non-null facts
    parts: list[str] = []
    opener = rng.choice(HINGLISH_OPENERS).format(title=title)
    if company:
        parts.append(f"{opener} at {company}.")
    else:
        parts.append(f"{opener} for a well-funded Indian startup (company name confidential until shortlist).")

    if location and work_mode == "remote":
        parts.append(f"Humari headquarters {location} mein hai, though team India-wide distributed hai.")
    elif location:
        parts.append(f"Job location {location} mein rahegi.")
    else:
        parts.append("Specific city constraint abhi fix nahi ki gayi hai.")

    if work_mode:
        parts.append(rng.choice(WORK_MODE_PHRASES[work_mode]))

    parts.append(
        f"Is role mein aapka main focus hoga to {task1}, aur saath hi {task2}. "
        f"Day-to-day kaam mein aap cross-functional squads ke saath milke high-impact deliverables ship karoge aur quality standards maintain karoge."
    )
    parts.append(f"Core skills jo hum dekh rahe hain: {skills}.")

    if min_exp is not None:
        exp_templates = [
            f"Candidate ke paas kam se kam {min_exp} years ka relevant experience hona chahiye.",
            f"Minimum {min_exp}+ yrs of hands-on industry experience required (isse kam wale abhi apply na karein).",
            f"We expect at least {min_exp} years of prior work experience in a similar function.",
        ]
        parts.append(rng.choice(exp_templates))
    else:
        parts.append("Experience bracket open hai—skills aur problem-solving mindset zyada matter karta hai.")

    if sal_max is not None:
        sal_templates = [
            f"Compensation budget {sal_min} se {sal_max} LPA ke beech rakha gaya hai based on interview performance.",
            f"Salary package up to {sal_max} LPA tak mil sakta hai for the right fit.",
            f"Annual CTC range {sal_min}-{sal_max} LPA rahega (fixed + performance component).",
        ]
        parts.append(rng.choice(sal_templates))
    else:
        parts.append("Salary package undisclosed hai aur interview rounds ke baad candidate expectations ke hisaab se discuss hoga.")

    parts.append(rng.choice(HINGLISH_CULTURE))
    parts.append(rng.choice(HINGLISH_PERKS))
    parts.append("Interested candidates apna updated resume aur portfolio/GitHub link share karein taaki hum jaldi call schedule kar sakein.")

    text = " ".join(parts)
    wc = len(text.split())
    # Pad cleanly without introducing any fake numbers/entities if < 85 words
    if wc < 85:
        text += " Shortlisted applicants ko HR team 48 ghante ke andar reach out karegi for the introductory discussion."
    # Trim safely if somehow > 195 words (our sentences typically land around 115-155 words)
    words = text.split()
    if len(words) > 195:
        text = " ".join(words[:195])

    return {
        "id": f"{split_prefix}_{idx:04d}",
        "input": text,
        "output": {
            "role_category": role_cat,
            "work_mode": work_mode,
            "company": company,
            "location": location,
            "min_experience_years": min_exp,
            "salary_lpa_max": sal_max,
        },
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261211)

    splits = [
        ("train", 1500, DATA_DIR / "train.jsonl"),
        ("val", 200, DATA_DIR / "val.jsonl"),
        ("test", 200, DATA_DIR / "test.jsonl"),
    ]

    summary: dict[str, Any] = {}
    for split_name, count, path in splits:
        rows = [_generate_one(i, split_name, rng) for i in range(count)]
        rng.shuffle(rows)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        wcs = [len(r["input"].split()) for r in rows]
        summary[split_name] = {
            "rows": len(rows),
            "min_words": min(wcs),
            "max_words": max(wcs),
            "avg_words": round(sum(wcs) / len(wcs), 1),
        }

    print("Generated Section B dataset:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
