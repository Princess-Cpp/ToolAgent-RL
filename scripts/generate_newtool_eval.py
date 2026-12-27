"""Generate a held-out tool set with new APIs for OOD evaluation.

The tools use domains/prefixes that do not appear in xLAM (clinic_, fleet_,
ledger_, cloud_, campus_).  Gold calls are constructed from templates; each
row keeps a gold assistant message so the standard SFT/RL tokenizer and
evaluator can be reused.  No prompt from this file is used for training.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import SYSTEM_PROMPT  # noqa: E402
from toolagent.metrics import evaluate_generation  # noqa: E402
from toolagent.schema import convert_tools  # noqa: E402


def tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "description": description, "parameters": parameters}


def p(description: str, kind: str = "str", *, required: bool = True, enum: list[str] | None = None) -> dict[str, Any]:
    spec: dict[str, Any] = {"type": kind, "description": description, "required": required}
    if enum:
        spec["enum"] = enum
    return spec


TOOL_SPECS: dict[str, list[dict[str, Any]]] = {
    "clinic": [
        tool(
            "clinic_find_doctor",
            "Find doctors matching a specialty at a clinic and optionally a date.",
            {
                "specialty": p("Medical specialty, e.g. cardiology or dermatology."),
                "clinic": p("Clinic name or clinic id."),
                "available_date": p("Date in YYYY-MM-DD.", required=False),
            },
        ),
        tool(
            "clinic_book_appointment",
            "Book an appointment for a patient with a specific doctor.",
            {
                "patient_id": p("Patient identifier."),
                "doctor_id": p("Doctor identifier."),
                "appointment_time": p("Appointment date and time in YYYY-MM-DD HH:MM."),
                "reason": p("Reason for the visit.", required=False),
            },
        ),
        tool(
            "clinic_reschedule_appointment",
            "Move an existing appointment to a new time.",
            {
                "appointment_id": p("Appointment identifier."),
                "new_time": p("New date and time in YYYY-MM-DD HH:MM."),
                "notify_patient": p("Whether to notify the patient.", "bool", required=False),
            },
        ),
        tool(
            "clinic_get_patient_summary",
            "Get a patient's summary; optionally include their medical history.",
            {
                "patient_id": p("Patient identifier."),
                "include_history": p("Whether to include medical history.", "bool", required=False),
            },
        ),
    ],
    "fleet": [
        tool(
            "fleet_check_inventory",
            "Check the available inventory for a SKU in a warehouse.",
            {
                "sku": p("Stock keeping unit."),
                "warehouse": p("Warehouse name or code."),
                "include_reserved": p("Whether to include reserved units.", "bool", required=False),
            },
        ),
        tool(
            "fleet_create_shipment",
            "Create a shipment for an order.",
            {
                "order_id": p("Order identifier."),
                "sku": p("Stock keeping unit."),
                "quantity": p("Number of units.", "int"),
                "destination": p("Destination city or address."),
                "expedited": p("Whether to use expedited shipping.", "bool", required=False),
            },
        ),
        tool(
            "fleet_cancel_shipment",
            "Cancel a shipment.",
            {
                "shipment_id": p("Shipment identifier."),
                "reason": p("Cancellation reason.", required=False),
            },
        ),
        tool(
            "fleet_get_order_status",
            "Get the current status of an order.",
            {"order_id": p("Order identifier.")},
        ),
    ],
    "ledger": [
        tool(
            "ledger_get_balance",
            "Get the balance of an account, optionally in a specific currency.",
            {
                "account_id": p("Account identifier."),
                "currency": p("ISO currency code.", required=False),
            },
        ),
        tool(
            "ledger_transfer_funds",
            "Transfer funds between two accounts.",
            {
                "source_account": p("Source account identifier."),
                "target_account": p("Target account identifier."),
                "amount": p("Amount to transfer.", "float"),
                "memo": p("Transfer memo.", required=False),
            },
        ),
        tool(
            "ledger_freeze_card",
            "Freeze a card for a stated reason.",
            {"card_id": p("Card identifier."), "reason": p("Freeze reason.")},
        ),
        tool(
            "ledger_list_transactions",
            "List transactions for an account in an optional date range.",
            {
                "account_id": p("Account identifier."),
                "start_date": p("Start date in YYYY-MM-DD.", required=False),
                "end_date": p("End date in YYYY-MM-DD.", required=False),
                "limit": p("Maximum number of rows.", "int", required=False),
            },
        ),
    ],
    "cloud": [
        tool(
            "cloud_list_deployments",
            "List deployments for a service and environment.",
            {
                "service": p("Service name."),
                "environment": p("Environment, e.g. staging or production."),
                "status": p("Optional deployment status filter.", required=False),
            },
        ),
        tool(
            "cloud_scale_service",
            "Scale a service to a requested number of replicas.",
            {
                "service": p("Service name."),
                "environment": p("Environment."),
                "replicas": p("Desired replica count.", "int"),
            },
        ),
        tool(
            "cloud_restart_instance",
            "Restart a compute instance, optionally forcing it.",
            {
                "instance_id": p("Instance identifier."),
                "force": p("Whether to force the restart.", "bool", required=False),
            },
        ),
        tool(
            "cloud_fetch_logs",
            "Fetch recent logs for an instance.",
            {
                "instance_id": p("Instance identifier."),
                "since_minutes": p("Look-back window in minutes.", "int", required=False),
                "level": p("Log level filter.", required=False),
            },
        ),
    ],
    "campus": [
        tool(
            "campus_search_course",
            "Search courses in a department, optionally by keyword and semester.",
            {
                "department": p("Department name."),
                "keyword": p("Optional course keyword.", required=False),
                "semester": p("Optional semester, e.g. 2026-Fall.", required=False),
            },
        ),
        tool(
            "campus_enroll_course",
            "Enroll a student in a course, optionally joining the waitlist if full.",
            {
                "student_id": p("Student identifier."),
                "course_id": p("Course identifier."),
                "waitlist": p("Whether to join the waitlist.", "bool", required=False),
            },
        ),
        tool(
            "campus_book_room",
            "Book a study room for a time interval.",
            {
                "room_id": p("Room identifier."),
                "start_time": p("Start time in YYYY-MM-DD HH:MM."),
                "duration_minutes": p("Duration in minutes.", "int"),
                "purpose": p("Optional booking purpose.", required=False),
            },
        ),
        tool(
            "campus_get_student_schedule",
            "Get a student's schedule, optionally for a single date.",
            {
                "student_id": p("Student identifier."),
                "date": p("Optional date in YYYY-MM-DD.", required=False),
            },
        ),
    ],
}


def calls_to_xml(calls: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for call in calls:
        lines = ["<tool_call>", f"<function={call['name']}>"]
        for key, value in call["arguments"].items():
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, bool):
                rendered = "true" if value else "false"
            else:
                rendered = str(value)
            lines.extend([f"<parameter={key}>", rendered, "</parameter>"])
        lines.extend(["</function>", "</tool_call>"])
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def make_row(row_id: str, domain: str, query: str, gold_calls: list[dict[str, Any]], tools_flat: list[dict[str, Any]]) -> dict[str, Any]:
    converted_tools = convert_tools(tools_flat)
    assistant_calls = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": call["name"], "arguments": call["arguments"]},
        }
        for index, call in enumerate(gold_calls)
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": assistant_calls},
    ]
    return {
        "id": row_id,
        "messages": messages,
        "tools": converted_tools,
        "enable_thinking": False,
        "gold_calls": gold_calls,
        "meta": {
            "domain": domain,
            "num_tools": len(converted_tools),
            "num_calls": len(gold_calls),
            "source": "synthetic_newtool",
        },
    }


def build_rows(seed: int = 2026) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    counter = 0
    domains = list(TOOL_SPECS)
    dates = ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"]
    times = ["09:00", "10:30", "13:00", "14:30", "16:00"]

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"newtool-{counter:04d}"

    def distractors(domain: str, count: int = 2) -> list[dict[str, Any]]:
        others = [d for d in domains if d != domain]
        chosen = rng.sample(others, min(len(others), count))
        return [rng.choice(TOOL_SPECS[d]) for d in chosen]

    def emit(domain: str, query: str, calls: list[dict[str, Any]], extra_tools: list[dict[str, Any]] | None = None) -> None:
        tools = list(TOOL_SPECS[domain]) + list(extra_tools or []) + distractors(domain)
        rows.append(make_row(next_id(), domain, query, calls, tools))

    for rep in range(8):
        date = dates[rep % len(dates)]
        time = times[rep % len(times)]
        # ----- clinic -----
        specialty = rng.choice(["cardiology", "dermatology", "neurology", "orthopedics", "pediatrics"])
        clinic = rng.choice(["North Clinic", "Riverside Clinic", "Central Clinic"])
        patient = f"P{rng.randint(1000, 9999)}"
        doctor = f"D{rng.randint(100, 999)}"
        appt = f"A{rng.randint(10000, 99999)}"
        reason = rng.choice(["follow-up", "annual check", "consultation", "screening"])
        emit("clinic", f"Find a {specialty} doctor at {clinic} who is available on {date}.", [{"name": "clinic_find_doctor", "arguments": {"specialty": specialty, "clinic": clinic, "available_date": date}}])
        emit("clinic", f"Book patient {patient} with doctor {doctor} on {date} at {time}; reason: {reason}.", [{"name": "clinic_book_appointment", "arguments": {"patient_id": patient, "doctor_id": doctor, "appointment_time": f"{date} {time}", "reason": reason}}])
        notify = rng.choice([True, False])
        emit("clinic", f"Move appointment {appt} to {date} at {time} and {'notify' if notify else 'do not notify'} the patient.", [{"name": "clinic_reschedule_appointment", "arguments": {"appointment_id": appt, "new_time": f"{date} {time}", "notify_patient": notify}}])
        include_history = rng.choice([True, False])
        emit("clinic", f"Get the summary for patient {patient}{' and include medical history' if include_history else ''}.", [{"name": "clinic_get_patient_summary", "arguments": {"patient_id": patient, "include_history": include_history}}])
        emit("clinic", f"Get the summary for patient {patient} and book an appointment with doctor {doctor} on {date} at {time}.", [{"name": "clinic_get_patient_summary", "arguments": {"patient_id": patient}}, {"name": "clinic_book_appointment", "arguments": {"patient_id": patient, "doctor_id": doctor, "appointment_time": f"{date} {time}"}}])

        # ----- fleet -----
        sku = f"SKU-{rng.randint(100, 999)}"
        warehouse = rng.choice(["WH-1", "WH-2", "East Hub"])
        order = f"O{rng.randint(10000, 99999)}"
        qty = rng.randint(1, 50)
        destination = rng.choice(["Shanghai", "Beijing", "Shenzhen", "Chengdu"])
        shipment = f"S{rng.randint(10000, 99999)}"
        emit("fleet", f"Check inventory for SKU {sku} at {warehouse}.", [{"name": "fleet_check_inventory", "arguments": {"sku": sku, "warehouse": warehouse}}])
        expedited = rng.choice([True, False])
        emit("fleet", f"Create a shipment for order {order}: {qty} units of {sku} to {destination}{' with expedited shipping' if expedited else ''}.", [{"name": "fleet_create_shipment", "arguments": {"order_id": order, "sku": sku, "quantity": qty, "destination": destination, "expedited": expedited}}])
        emit("fleet", f"Cancel shipment {shipment}; reason: customer changed mind.", [{"name": "fleet_cancel_shipment", "arguments": {"shipment_id": shipment, "reason": "customer changed mind"}}])
        emit("fleet", f"What is the current status of order {order}?", [{"name": "fleet_get_order_status", "arguments": {"order_id": order}}])
        emit("fleet", f"Check SKU {sku} inventory at {warehouse} and create a shipment of {qty} units for order {order} to {destination}.", [{"name": "fleet_check_inventory", "arguments": {"sku": sku, "warehouse": warehouse}}, {"name": "fleet_create_shipment", "arguments": {"order_id": order, "sku": sku, "quantity": qty, "destination": destination}}])

        # ----- ledger -----
        account = f"ACC{rng.randint(1000, 9999)}"
        target = f"ACC{rng.randint(1000, 9999)}"
        card = f"CARD{rng.randint(1000, 9999)}"
        amount = round(rng.uniform(10, 5000), 2)
        currency = rng.choice(["USD", "EUR", "CNY"])
        emit("ledger", f"What is the balance of account {account} in {currency}?", [{"name": "ledger_get_balance", "arguments": {"account_id": account, "currency": currency}}])
        emit("ledger", f"Transfer {amount} {currency} from {account} to {target}; memo: rent.", [{"name": "ledger_transfer_funds", "arguments": {"source_account": account, "target_account": target, "amount": amount, "memo": "rent"}}])
        emit("ledger", f"Freeze card {card} because of suspected fraud.", [{"name": "ledger_freeze_card", "arguments": {"card_id": card, "reason": "suspected fraud"}}])
        start = dates[rep % len(dates)]
        end = dates[(rep + 1) % len(dates)]
        limit = rng.randint(5, 50)
        emit("ledger", f"List transactions for account {account} from {start} to {end}, limit {limit}.", [{"name": "ledger_list_transactions", "arguments": {"account_id": account, "start_date": start, "end_date": end, "limit": limit}}])
        emit("ledger", f"Check the balance of account {account} and transfer {amount} from {account} to {target}.", [{"name": "ledger_get_balance", "arguments": {"account_id": account}}, {"name": "ledger_transfer_funds", "arguments": {"source_account": account, "target_account": target, "amount": amount}}])

        # ----- cloud -----
        service = rng.choice(["payments-api", "search-api", "profile-web", "billing-worker"])
        environment = rng.choice(["staging", "production", "dev"])
        instance = f"i-{rng.randint(1000, 9999)}"
        replicas = rng.randint(2, 10)
        minutes = rng.choice([10, 30, 60, 240])
        level = rng.choice(["error", "warn", "info"])
        emit("cloud", f"List deployments for service {service} in {environment}.", [{"name": "cloud_list_deployments", "arguments": {"service": service, "environment": environment}}])
        emit("cloud", f"Scale service {service} in {environment} to {replicas} replicas.", [{"name": "cloud_scale_service", "arguments": {"service": service, "environment": environment, "replicas": replicas}}])
        force = rng.choice([True, False])
        emit("cloud", f"Restart instance {instance}{' with force' if force else ''}.", [{"name": "cloud_restart_instance", "arguments": {"instance_id": instance, "force": force}}])
        emit("cloud", f"Fetch logs for instance {instance} from the last {minutes} minutes at level {level}.", [{"name": "cloud_fetch_logs", "arguments": {"instance_id": instance, "since_minutes": minutes, "level": level}}])
        emit("cloud", f"Scale service {service} in {environment} to {replicas} replicas and fetch logs for instance {instance} from the last {minutes} minutes.", [{"name": "cloud_scale_service", "arguments": {"service": service, "environment": environment, "replicas": replicas}}, {"name": "cloud_fetch_logs", "arguments": {"instance_id": instance, "since_minutes": minutes}}])

        # ----- campus -----
        department = rng.choice(["Computer Science", "Mathematics", "Economics", "Physics"])
        keyword = rng.choice(["machine learning", "linear algebra", "game theory", "quantum mechanics"])
        semester = rng.choice(["2026-Fall", "2026-Spring", "2027-Spring"])
        student = f"ST{rng.randint(10000, 99999)}"
        course = f"COURSE-{rng.randint(100, 999)}"
        room = f"ROOM-{rng.randint(100, 999)}"
        duration = rng.choice([30, 60, 90, 120])
        emit("campus", f"Search {department} courses for {keyword} in {semester}.", [{"name": "campus_search_course", "arguments": {"department": department, "keyword": keyword, "semester": semester}}])
        waitlist = rng.choice([True, False])
        emit("campus", f"Enroll student {student} in course {course}{' and add them to the waitlist' if waitlist else ''}.", [{"name": "campus_enroll_course", "arguments": {"student_id": student, "course_id": course, "waitlist": waitlist}}])
        emit("campus", f"Book room {room} on {date} at {time} for {duration} minutes for group study.", [{"name": "campus_book_room", "arguments": {"room_id": room, "start_time": f"{date} {time}", "duration_minutes": duration, "purpose": "group study"}}])
        emit("campus", f"Show student {student}'s schedule for {date}.", [{"name": "campus_get_student_schedule", "arguments": {"student_id": student, "date": date}}])
        emit("campus", f"Search {department} courses for {keyword} and enroll student {student} in course {course}.", [{"name": "campus_search_course", "arguments": {"department": department, "keyword": keyword}}, {"name": "campus_enroll_course", "arguments": {"student_id": student, "course_id": course}}])

    return rows


def validate_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        gold_text = calls_to_xml(row["gold_calls"])
        evaluation = evaluate_generation(gold_text, row["gold_calls"], row["tools"])
        if not (evaluation["legal_ok"] and evaluation["tool_call_exact_semantic"]):
            raise RuntimeError(
                f"gold call not legal for {row['id']}: {evaluation['reasons']} "
                f"{row['gold_calls']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/processed/newtool_val.jsonl")
    parser.add_argument("--manifest", default="data/processed/newtool_manifest.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rows = build_rows(args.seed)
    validate_rows(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    domains = Counter(row["meta"]["domain"] for row in rows)
    calls = Counter(row["meta"]["num_calls"] for row in rows)
    manifest = {
        "rows": len(rows),
        "seed": args.seed,
        "domains": dict(domains),
        "num_calls_distribution": dict(calls),
        "tool_count_min": min(row["meta"]["num_tools"] for row in rows),
        "tool_count_max": max(row["meta"]["num_tools"] for row in rows),
        "source": "synthetic_newtool",
        "used_for_training": False,
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
