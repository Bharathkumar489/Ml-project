import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import mock_llm, llm_client
from llm_client import call_llm, messages_from_prompt

LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV and broadband provider. "
          "Your task is to classify each customer ticket into exactly one category. "
          "The allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, with no other words. "
          "Do not create new labels.")
shots = pd.read_csv("data/raw/few_shot_examples.csv")
FEW = STRONG + "\n\nExamples:\n" + "\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots.text, shots.label))


def run_llm(prompt_value):
    """Plain function in the chain: send the prompt's messages to call_llm and return the text."""
    return call_llm(messages_from_prompt(prompt_value))


def run(system_prompt, texts):
    """Classify every ticket text with the given system prompt; return outputs and recovered rate limits."""
    mock_llm.reset(); llm_client.reset_stats()
    chain = (ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{ticket}")])
             | RunnableLambda(run_llm) | StrOutputParser())
    outs = [chain.invoke({"ticket": t}) for t in texts]
    return outs, llm_client.STATS["rate_limited"]


tk = pd.read_csv("data/raw/tickets.csv", keep_default_na=False)
tk = tk[tk.text.str.strip() != "..."].reset_index(drop=True)
print("readable tickets:", len(tk))
res = {}
for name, sp in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW)]:
    outs, rl = run(sp, tk.text.tolist())
    res[name] = outs
    valid = sum(o.strip() in LABELS for o in outs)
    correct = sum(o.strip() == t for o, t in zip(outs, tk.true_category))
    print(f"{name}: valid {valid}/{len(tk)} | correct {correct} ({correct/len(tk)*100:.2f}%) | recovered rate limits {rl}")

out = pd.DataFrame({"ticket_id": tk.ticket_id, "true_category": tk.true_category,
                    "zero_shot": res["zero_shot"], "few_shot": res["few_shot"]})
out.to_csv("outputs/ticket_classification.csv", index=False)
wrong = out[out.few_shot != out.true_category]
print("\nfew-shot mistakes:", len(wrong))
for _, r in wrong.iterrows():
    print(f"  {r.ticket_id} true={r.true_category} predicted={r.few_shot} | {tk.set_index('ticket_id').text[r.ticket_id]}")
