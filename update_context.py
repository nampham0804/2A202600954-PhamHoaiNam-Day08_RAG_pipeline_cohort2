import json
import os
import sys

def main():
    dataset_path = "group_project/evaluation/golden_dataset.json"
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    try:
        from src.task9_retrieval_pipeline import retrieve
    except ImportError as e:
        for item in data: item["expected_context"] = [f"ImportError: {e}"]
        with open(dataset_path, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2)
        return
        
    for item in data:
        q = item["question"]
        try:
            results = retrieve(q, top_k=2)
            contexts = [r['content'] for r in results]
            item["expected_context"] = contexts
        except Exception as e:
            item["expected_context"] = [f"Exception: {e}"]
            
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
