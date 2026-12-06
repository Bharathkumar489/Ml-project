import re
import pandas as pd
import mock_llm, llm_client, rag
from rag import PolicyIndex, chunk_text, load_policies, answer, ungrounded_answer, FALLBACK


def norm(t):
    """Lower-case and collapse whitespace so stray line breaks do not hide a fact."""
    return " ".join(t.split()).lower()


policies = load_policies()
print("(a) chunks per file:", {n: len(chunk_text(t)) for n, t in policies.items()},
      "| total:", sum(len(chunk_text(t)) for t in policies.values()))
idx = PolicyIndex(400, 60)
print("(b) embedding function used:", rag.EMBEDDER_NAME, "| chunks stored:", len(idx.docs))
print("    cosine self-check (should be about 1.0):", round(idx.retrieve(idx.docs[0], 1)[0]["similarity"], 3))

ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
hits_all = {r.question: idx.retrieve(r.question, 3) for _, r in ev.iterrows()}
ans_mask = ev.expected_file != ""
top3 = sum(ev.expected_file[i] in [h["source"] for h in hits_all[ev.question[i]]] for i in ev.index[ans_mask])
top1 = sum(ev.expected_file[i] == hits_all[ev.question[i]][0]["source"] for i in ev.index[ans_mask])
sa = [hits_all[q][0]["similarity"] for q in ev.question[ans_mask]]
su = [hits_all[q][0]["similarity"] for q in ev.question[~ans_mask]]
print(f"(c) answerable: top-3 file hits {top3}/12, top-1 file {top1}/12 | similarity {min(sa):.3f} to {max(sa):.3f} (mean {sum(sa)/12:.3f})")
print("    unanswerable top-1 similarities:", [(q[:40], round(s, 3)) for q, s in zip(ev.question[~ans_mask], su)])


def keyword_top1(q):
    """Keyword baseline: the policy file sharing the most non-stop words with the question (ties to first by name)."""
    qw = set(re.findall(r"[a-z]+", q.lower())) - mock_llm.STOP
    best, best_n = None, -1
    for name, text in sorted(policies.items()):
        n = len(qw & set(re.findall(r"[a-z]+", text.lower())))
        if n > best_n:
            best, best_n = name, n
    return best


kw = sum(keyword_top1(ev.question[i]) == ev.expected_file[i] for i in ev.index[ans_mask])
print(f"    keyword baseline top-1 correct: {kw}/12")

lo, hi = min(sa), max(su)
thr = round((lo + hi) / 2, 3)
print(f"(d) lowest answerable {lo:.3f}, highest unanswerable {hi:.3f} -> window {lo-hi:.3f}, threshold {thr} "
      f"(margin about {(lo-hi)/2:.3f} each side)")

mock_llm.reset(); llm_client.reset_stats()
grounded = {r.question: answer(r.question, idx, thr) for _, r in ev.iterrows()}
mock_llm.reset(); llm_client.reset_stats()
ungrounded = {r.question: ungrounded_answer(r.question) for _, r in ev.iterrows()}
facts_ok = sum(norm(ev.expected_fact[i]) in norm(grounded[ev.question[i]]["answer"]) for i in ev.index[ans_mask])
fallback_ok = sum(grounded[q]["answer"] == FALLBACK for q in ev.question[~ans_mask])
print(f"    grounded answers containing the expected fact: {facts_ok}/12 | unanswerable given the fallback: {fallback_ok}/4")
print("    distinct ungrounded answers across 16 questions:", len(set(ungrounded.values())))
for i in ev.index:
    if ev.expected_file[i] and norm(ev.expected_fact[i]) not in norm(grounded[ev.question[i]]["answer"]):
        print("    MISSING FACT:", ev.question[i], "->", repr(grounded[ev.question[i]]["answer"]))

rows = []
for _, r in ev.iterrows():
    h = hits_all[r.question]
    rows.append({"question": r.question, "expected_file": r.expected_file, "top1_source": h[0]["source"],
                 "top1_similarity": round(h[0]["similarity"], 3),
                 "hit_at_3": (r.expected_file in [x["source"] for x in h]) if r.expected_file else "",
                 "grounded_answer": grounded[r.question]["answer"], "ungrounded_answer": ungrounded[r.question]})
pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)

print("\n(e) chunk size comparison (answerable questions)")
for size, ov, idx_x in [(400, 60, idx), (200, 30, PolicyIndex(200, 30))]:
    in_top3 = sum(any(norm(ev.expected_fact[i]) in norm(h["text"]) for h in idx_x.retrieve(ev.question[i], 3))
                  for i in ev.index[ans_mask])
    out = {}
    for label, t in [("with threshold", thr), ("no threshold", -1.0)]:
        mock_llm.reset()
        out[label] = sum(norm(ev.expected_fact[i]) in norm(answer(ev.question[i], idx_x, t)["answer"]) for i in ev.index[ans_mask])
    print(f"  size {size}/{ov}: chunks {len(idx_x.docs)} | fact in top-3 chunks {in_top3}/12 | grounded answers with fact {out}")
