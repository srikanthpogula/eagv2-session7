import json

with open('faiss_index/metadata.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f'Total entries: {len(data)}')
print(f'First entry keys: {list(data[0].keys())}')
print(f'Last entry keys: {list(data[-1].keys())}')
print(f'Has url field: {"url" in data[0]}')
print(f'Has id field: {"id" in data[0]}')
print(f'Has text_snippet: {"text_snippet" in data[0]}')
print(f'Sample IDs: {[d.get("id") for d in data[:5]]}')
print(f'Unique URLs count: {len(set(d.get("url") for d in data if d.get("url")))}')

