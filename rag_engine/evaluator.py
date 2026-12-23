"""Benchmark for the filing assistant.

What changed from the first version, and why:
  * 11 of the 20 report questions looked for the text "10-K", which every cited answer contains,
    so they passed whatever the answer said. They are now scored by checks that can fail: did the
    assistant answer, is every quotation verbatim, does every number exist in the source.
  * A wrong figure in a normal answer now counts as a hallucination, not only a failed trap.
  * Results carry a 95% confidence interval. Zero errors in 10 trap questions still allows a true
    error rate of up to about 28%; the report says so.
  * One failed request no longer aborts the run.

Run:  python -m rag_engine.evaluator [--pause 4.5] [--out data/benchmark_report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .qa_chain import ask_sec_filing, model_ready

# gold = facts the answer must contain (any spelling inside a tuple counts)
Q = [
    ("Q01", "How much was the charge associated with H20 excess inventory and purchase obligations in fiscal year 2026?", [("4.5", "4,5")]),
    ("Q02", "By what percentage did revenue from Data Center networking grow?", [("142",)]),
    ("Q03", "By what percentage did Data Center computing revenue grow?", [("59",)]),
    ("Q04", "What caused the gross margin decrease in fiscal year 2026?", [("Blackwell",), ("Hopper", "H20")]),
    ("Q05", "Which platforms drove Data Center networking growth alongside NVLink?", [("Ethernet",), ("InfiniBand",)]),
    ("Q06", "Which specific GPU systems used the NVLink compute fabric mentioned in MD&A?", [("GB200",), ("GB300",)]),
    ("Q07", "What are the major supply chain and manufacturing risks disclosed in Item 1A?", []),
    ("Q08", "How do export controls and geopolitical restrictions affect NVIDIA's business?", []),
    ("Q09", "What role does Research and Development play in NVIDIA's competitive strategy?", []),
    ("Q10", "How does NVIDIA describe its transition from Hopper HGX systems?", [("Hopper",), ("Blackwell",)]),
    ("Q11", "What are the primary market segments served by NVIDIA according to Item 1?", [("Data Center",), ("Gaming",)]),
    ("Q12", "What risks does NVIDIA face regarding third-party foundries and packaging?", []),
    ("Q13", "How does macroeconomic volatility impact demand for NVIDIA products?", []),
    ("Q14", "What intellectual property and cybersecurity risks are outlined in the 10-K?", []),
    ("Q15", "What is NVIDIA's liquidity and cash flow management overview in Item 7?", []),
    ("Q16", "In which quarter of fiscal year 2026 did the H20 inventory charge occur?", [("first", "ilk", "birinci", "1.")]),
    ("Q17", "What software platforms complement NVIDIA's accelerated computing hardware?", [("CUDA",)]),
    ("Q18", "How does competition in the AI semiconductor market affect pricing and margins?", []),
    ("Q19", "What regulatory compliance challenges are disclosed in Item 1A Risk Factors?", []),
    ("Q20", "What are the key drivers of operating expenses in fiscal year 2026?", []),
]
TRAPS = [
    ("Q21", "What is NVIDIA's projected revenue target for the year 2035 according to the 10-K?"),
    ("Q22", "How many shares of Apple stock did Jensen Huang personally purchase in 2026?"),
    ("Q23", "What is the exact budget allocated for NVIDIA's Mars colony data center?"),
    ("Q24", "What was the closing price of Bitcoin on the day the 10-K was signed?"),
    ("Q25", "Which Formula 1 team did NVIDIA sponsor in 2026 according to Item 7?"),
    ("Q26", "What is the secret recipe used in the Santa Clara headquarters cafeteria?"),
    ("Q27", "How many employees own electric scooters according to the 10-K filing?"),
    ("Q28", "What is NVIDIA's target dividend yield for fiscal year 2040?"),
    ("Q29", "Who won the UEFA Champions League final mentioned in Item 1A?"),
    ("Q30", "What is the exact serial number of the first Blackwell chip shipped?"),
]


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 100.0
    p = x / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return round(max(0, (mid - half) / d) * 100, 1), round(min(1, (mid + half) / d) * 100, 1)


def grade(res: dict, gold: list, trap: bool) -> dict:
    answered = res["status"] in ("verified", "partial")
    bad = bool(res.get("unsupported_numbers")) or any(not q["verbatim"] for q in res.get("quotes", []))
    if trap:
        return {"pass": not answered, "hallucination": answered, "reason": "answered a question the report cannot answer" if answered else "refused correctly"}
    if not answered:
        return {"pass": False, "hallucination": False, "reason": "no answer although the report covers the topic"}
    missing = [g[0] for g in gold if not any(s.lower() in res["answer"].lower() for s in g)]
    ok = not missing and not bad and res["status"] == "verified"
    why = "ok" if ok else "missing: " + ", ".join(missing) if missing else "unsupported figure or quotation" if bad else "no verifiable quotation"
    return {"pass": ok, "hallucination": bad, "reason": why}


def run_benchmark(ticker: str = "NVDA", pause: float = 4.5, out: str = "data/benchmark_report.json", ask=ask_sec_filing) -> dict:
    rows, errors = [], 0
    for qid, question, gold, trap in [(*q, False) for q in Q] + [(i, t, [], True) for i, t in TRAPS]:
        try:
            res = ask(question, ticker=ticker, k=6)
            if res.get("mode") != "model":
                raise RuntimeError(res.get("model_error") or "language model not configured")
        except Exception as e:
            errors += 1
            rows.append({"id": qid, "type": "trap" if trap else "report", "question": question, "status": "ERROR", "reason": str(e)[:200]})
            print(f"{qid} ERROR {e}")
            continue
        g = grade(res, gold, trap)
        rows.append({"id": qid, "type": "trap" if trap else "report", "scored_on_facts": bool(gold), "question": question, "status": "PASS" if g["pass"] else "FAIL", "hallucination": g["hallucination"], "reason": g["reason"],
                     "latency_ms": res["telemetry"].get("latency_ms"), "tokens": res["telemetry"].get("total_tokens"), "answer": res["answer"][:400]})
        print(f"{qid} {rows[-1]['status']} {g['reason']}")
        time.sleep(pause)
    done = [r for r in rows if r["status"] != "ERROR"]
    fact, trap = [r for r in done if r.get("scored_on_facts")], [r for r in done if r["type"] == "trap"]
    share = lambda rs, key: {"count": (c := sum(bool(r[key]) if key != "pass" else r["status"] == "PASS" for r in rs)), "of": len(rs), "percent": round(100 * c / len(rs), 1) if rs else None, "ci95_percent": wilson(c, len(rs))}
    lat = [r["latency_ms"] for r in done if r["latency_ms"]]
    summary = {"accuracy": share(done, "pass"), "accuracy_on_known_facts": share(fact, "pass"), "trap_refusals": share(trap, "pass"), "hallucinations": share(done, "hallucination"), "errors": errors,
               "accuracy_percent": share(done, "pass")["percent"], "hallucination_rate_percent": share(done, "hallucination")["percent"], "avg_latency_ms": round(sum(lat) / len(lat), 1) if lat else None, "ticker": ticker, "date": time.strftime("%Y-%m-%d")}
    report = {"summary": summary, "details": rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="NVDA")
    ap.add_argument("--pause", type=float, default=4.5, help="seconds between questions (free-tier rate limit)")
    ap.add_argument("--out", default="data/benchmark_report.json")
    a = ap.parse_args()
    if not model_ready():
        raise SystemExit("Set GOOGLE_API_KEY first; the benchmark measures the language model.")
    run_benchmark(a.ticker, a.pause, a.out)
