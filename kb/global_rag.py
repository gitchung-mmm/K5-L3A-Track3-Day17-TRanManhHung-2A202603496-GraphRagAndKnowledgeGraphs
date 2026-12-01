"""Bonus — Microsoft GraphRAG Global Search via Louvain community summaries.

    python -m kb.global_rag --build          # detect communities + summarize -> out/community_summaries.json
    python -m kb.global_rag --eval           # evaluate on `aggregation` questions vs flat/graph/hybrid/wiki
    python -m kb.global_rag "Which centrality measures..."

Follows Edge et al. (2024, arXiv:2404.16130):
  1. Partition the knowledge graph into communities with `nx.community.louvain_communities`.
  2. Summarize each community's facts and entities with [slug] citations (once, offline).
  3. At query time (Global Search map-reduce):
     - Map: extract partial points + relevance score (0-10) from each community summary.
     - Reduce: synthesize the highest-scoring partial points into a final answer with `generate()`.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import networkx as nx

from . import benchmark, config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load as load_graph
from .graph_rag import SKIP_RELATIONS, _label

COMMUNITIES_FILE = config.OUT / "community_summaries.json"

SUMMARY_SYSTEM = """You summarize one community of entities and facts from the Graph Nexus JavaScript SDK knowledge graph.
Write a concise, factual summary (4-8 bullet points) covering the main concepts, APIs, options, defaults,
comparisons, and constraints in this community. Preserve exact API names, method signatures, option keys, and default values (e.g., `Class.method`, `optionName: value`)
and cite source page slugs in square brackets [slug] on every bullet."""

MAP_SYSTEM = """You are the Map step of GraphRAG Global Search.
Given a user question and ONE community summary from the Graph Nexus SDK knowledge graph, extract any facts
from this community that help answer the question.
Reply with one JSON object and nothing else:
{"score": <integer 0 to 10; 0 if irrelevant>, "points": "<concise bullet points with [slug] citations, or empty>"}"""


def _semantic_undirected(g: nx.MultiDiGraph) -> nx.Graph:
    """Undirected projection of the knowledge graph excluding structural edges."""
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS or u == v:
            continue
        w = 3.0 if d.get("layer") == "llm" else float(d.get("weight", 1.0))
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)
    return ug


def _summarize_one(item: tuple[int, list[str], list[str]]) -> dict:
    cid, pages, fact_lines = item
    prompt = (
        f"Community #{cid}\n"
        f"Member pages ({len(pages)}): {', '.join(pages[:20])}\n\n"
        f"Facts & relationships:\n" + "\n".join(fact_lines[:80])
    )
    summary = llm.chat(prompt, system=SUMMARY_SYSTEM, tier="fast", max_tokens=700).strip()
    return {"id": cid, "pages": pages, "num_facts": len(fact_lines), "summary": summary}


def build_communities(resolution: float = 1.0, min_nodes: int = 5, seed: int = 42) -> dict:
    """Detect Louvain communities and summarize each one into out/community_summaries.json."""
    g = load_graph()
    ug = _semantic_undirected(g)
    raw_comms = sorted(
        nx.community.louvain_communities(ug, weight="weight", resolution=resolution, seed=seed),
        key=len,
        reverse=True,
    )
    llm.reset_usage()
    jobs = []
    for cid, cnodes in enumerate(raw_comms):
        if len(cnodes) < min_nodes:
            continue
        pages = sorted({n[5:] for n in cnodes if n.startswith("page:")})
        facts = []
        seen = set()
        for u, v, d in g.edges(data=True):
            if d.get("layer") != "llm":
                continue
            if u in cnodes or v in cnodes:
                src = d.get("source", "")
                line = f"- {_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{src}] \"{d.get('evidence', '')}\""
                if line not in seen:
                    seen.add(line)
                    facts.append(line)
        if not facts and not pages:
            continue
        jobs.append((cid, pages, facts))

    print(f"  Louvain found {len(raw_comms)} communities; summarizing {len(jobs)} (>= {min_nodes} nodes) ...")
    summaries = llm.pmap(_summarize_one, jobs)
    u = llm.reset_usage()
    payload = {
        "resolution": resolution,
        "total_communities": len(raw_comms),
        "summarized": len(summaries),
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "llm_seconds": round(u.seconds, 1),
        "cost_usd": round(u.cost_usd(), 4),
        "communities": summaries,
    }
    COMMUNITIES_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _load_communities() -> list[dict]:
    if not COMMUNITIES_FILE.exists():
        raise SystemExit("out/community_summaries.json missing: run `python -m kb.global_rag --build` first")
    return json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))["communities"]


def _map_community(args: tuple[str, dict]) -> dict:
    question, comm = args
    prompt = f"Question: {question}\n\nCommunity #{comm['id']} summary:\n{comm['summary']}"
    raw = llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=400)
    data = llm.parse_json(raw, default={})
    if not isinstance(data, dict):
        data = {}
    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    points = str(data.get("points", "") or "").strip()
    return {"id": comm["id"], "score": score, "points": points, "pages": comm["pages"]}


def answer(question: str, top_k: int = 6) -> dict:
    """Global Search (map-reduce over all Louvain community summaries)."""
    comms = _load_communities()
    mapped = llm.pmap(_map_community, [(question, c) for c in comms])
    relevant = [m for m in mapped if m["score"] > 0 and m["points"]]
    relevant.sort(key=lambda m: -m["score"])
    kept = relevant[:top_k]

    context = "\n\n".join(
        f"[Community #{m['id']} (relevance {m['score']}/10)]\n{m['points']}" for m in kept
    ) or "No relevant community summaries found."
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    if not cited:
        cited = [s for m in kept for s in m["pages"] if s in known]
    pages = list(dict.fromkeys(cited))
    ans = generate(question, context)
    return {
        "answer": ans,
        "pages": pages,
        "communities_used": [m["id"] for m in kept],
        "context_tokens": llm.approx_tokens(context),
    }


def eval_aggregation() -> None:
    """Evaluate Global Search on the `aggregation` questions and print comparison."""
    qs = [q for q in benchmark.load_questions() if q["type"] == "aggregation"]
    print(f"Evaluating Global Search on {len(qs)} aggregation questions ...")
    results = []
    for q in qs:
        row = benchmark.run_one("global_louvain", answer, q)
        results.append(row)
        print(f"  {row['id']} score={row['score']} recall={row['recall']} calls={row['calls']} "
              f"cost=${row['cost_usd']:.4f} | reason: {row['reason']}")
    avg_acc = sum(r["score"] for r in results) / len(results)
    avg_rec = sum(r["recall"] for r in results if r["recall"] is not None) / len(results)
    print(f"\nGlobal Louvain aggregation avg: accuracy={100*avg_acc:.0f}% | recall={100*avg_rec:.0f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="detect Louvain communities and summarize")
    ap.add_argument("--eval", action="store_true", help="evaluate on aggregation questions")
    ap.add_argument("question", nargs="*")
    args = ap.parse_args()
    if args.build:
        meta = build_communities()
        print(json.dumps({k: v for k, v in meta.items() if k != "communities"}, indent=2))
    elif args.eval:
        eval_aggregation()
    else:
        q = " ".join(args.question) or "Which centrality measures in Nexus take link direction into account, and which do not?"
        out = answer(q)
        print(out["answer"], "\n\ncommunities:", out["communities_used"], "| pages:", ", ".join(out["pages"]))
