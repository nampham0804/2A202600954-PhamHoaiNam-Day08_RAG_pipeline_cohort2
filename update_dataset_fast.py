import json

def main():
    print("Loading vectorstore...")
    with open("data/vectorstore.json", "r", encoding="utf-8") as f:
        vectorstore = json.load(f)
        
    contents = [doc["content"] for doc in vectorstore]
    
    dataset_path = "group_project/evaluation/golden_dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print("Matching contexts via overlap...")
    for item in data:
        ans = item["expected_answer"]
        q_tokens = set([t for t in ans.replace(",","").replace(".","").lower().split() if len(t) > 2])
        
        scores = []
        for c in contents:
            c_tokens = set([t for t in c.replace(",","").replace(".","").lower().split() if len(t) > 2])
            overlap = len(q_tokens.intersection(c_tokens))
            scores.append((overlap, c))
            
        scores.sort(key=lambda x: x[0], reverse=True)
        # Get top 2 contexts
        item["expected_context"] = [scores[0][1], scores[1][1]]
        
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("Done")

if __name__ == "__main__":
    main()
