import json, math

base = "/Users/amanchandrah/Documents/TDS W2/Week 4/hyde_hypothetical_retrieval"
rules = json.load(open(f"{base}/retrieval_rules.json"))
items = [json.loads(l) for l in open(f"{base}/items.jsonl")]
queries = json.load(open(f"{base}/queries.json"))

top_k = rules["top_k"]
cat_boost = rules["category_match_boost"]
recency_boost = rules["recency_boost"]

def l2_normalize(v):
    n = math.sqrt(sum(x*x for x in v))
    if n == 0:
        return v
    return [x/n for x in v]

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot/(na*nb)

result = {}
for q in queries:
    answers = q["hypothetical_answers"]
    dim = len(answers[0]["embedding"])
    summed = [0.0]*dim
    for a in answers:
        for i, v in enumerate(a["embedding"]):
            summed[i] += v
    hyde_vector = l2_normalize(summed)

    final = [q["raw_weight"]*qe + q["hyde_weight"]*he for qe, he in zip(q["query_embedding"], hyde_vector)]
    final = l2_normalize(final)

    scored = []
    for it in items:
        score = cosine(final, it["text_embedding"])
        if it["category"] == q["target_category"]:
            score += cat_boost
        if it["publish_year"] >= q["min_year"]:
            score += recency_boost
        scored.append((score, it["item_id"]))

    scored.sort(key=lambda x: (-x[0], x[1]))
    result[q["query_id"]] = [iid for _, iid in scored[:top_k]]

with open(f"{base}/answer.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(dict(list(result.items())[:3]), indent=2))
print("total:", len(result))
