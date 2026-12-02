#!/usr/bin/env python3
def failed_results(cases, records, routes):
    """Require complete results and validate every requested CPU configuration."""
    by_key = {(record["case"], record["route"]): record["status"] for record in records}
    failures = []
    for case in cases:
        good = {"NUMERIC_PASS"} if case.get("numeric") else {"RUN_OK_UNCHECKED", "NUMERIC_PASS"}
        for route in routes:
            status = by_key.get((case["id"], route))
            # A paired run records known upstream failures for comparison, but
            # they never exempt CPU failures. Standalone upstream runs are strict.
            if status is None or ((route == "cpu" or routes == ["upstream"]) and status not in good):
                failures.append(f"{case['id']} {route}: {status or 'MISSING'}")
    return failures
