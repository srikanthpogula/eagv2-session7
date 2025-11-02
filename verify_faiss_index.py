"""Script to verify FAISS index and metadata consistency"""
import json
import faiss
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
INDEX_FILE = ROOT / "faiss_index" / "index.bin"
METADATA_FILE = ROOT / "faiss_index" / "metadata.json"

# Expected dimension for nomic-embed-text
EXPECTED_DIMENSION = 768

print("=" * 60)
print("FAISS Index and Metadata Verification")
print("=" * 60)

# Check if files exist
if not INDEX_FILE.exists():
    print(f"❌ ERROR: Index file not found: {INDEX_FILE}")
    exit(1)

if not METADATA_FILE.exists():
    print(f"❌ ERROR: Metadata file not found: {METADATA_FILE}")
    exit(1)

print(f"✅ Index file found: {INDEX_FILE}")
print(f"✅ Metadata file found: {METADATA_FILE}")

# Load FAISS index
try:
    index = faiss.read_index(str(INDEX_FILE))
    print(f"\n📊 FAISS Index Properties:")
    print(f"   - Type: {type(index).__name__}")
    print(f"   - Dimension: {index.d}")
    print(f"   - Number of vectors: {index.ntotal}")
    print(f"   - Is trained: {index.is_trained}")
    
    # Check dimension
    if index.d == EXPECTED_DIMENSION:
        print(f"   ✅ Dimension matches expected (768 for nomic-embed-text)")
    else:
        print(f"   ⚠️  WARNING: Dimension {index.d} does not match expected {EXPECTED_DIMENSION}")
    
except Exception as e:
    print(f"❌ ERROR: Failed to load FAISS index: {e}")
    exit(1)

# Load metadata
try:
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    print(f"\n📄 Metadata Properties:")
    print(f"   - Total entries: {len(metadata)}")
    
    # Check if metadata is a list
    if not isinstance(metadata, list):
        print(f"   ❌ ERROR: Metadata should be a list, got {type(metadata)}")
        exit(1)
    
    if len(metadata) == 0:
        print(f"   ⚠️  WARNING: Metadata is empty")
    else:
        # Check structure of first entry
        first_entry = metadata[0]
        print(f"   - First entry keys: {list(first_entry.keys())}")
        
        # Check for required fields
        has_url = any('url' in entry for entry in metadata[:10])
        has_id = any('id' in entry for entry in metadata[:10])
        has_text = any('text_snippet' in entry or 'chunk' in entry for entry in metadata[:10])
        
        print(f"   - Has 'url' field: {'✅' if has_url else '❌'}")
        print(f"   - Has 'id' field: {'✅' if has_id else '❌'}")
        print(f"   - Has text field: {'✅' if has_text else '❌'}")
        
        # Check consistency of structure
        sample_keys = set(first_entry.keys())
        inconsistent = []
        for i, entry in enumerate(metadata[1:11]):  # Check first 10 entries
            if set(entry.keys()) != sample_keys:
                inconsistent.append(i + 1)
        
        if inconsistent:
            print(f"   ⚠️  WARNING: Inconsistent structure at indices: {inconsistent}")
        else:
            print(f"   ✅ Structure is consistent across entries")
    
except Exception as e:
    print(f"❌ ERROR: Failed to load metadata: {e}")
    exit(1)

# Compare sizes
print(f"\n🔍 Consistency Check:")
index_size = index.ntotal
metadata_size = len(metadata)

if index_size == metadata_size:
    print(f"   ✅ Index size ({index_size}) matches metadata size ({metadata_size})")
else:
    print(f"   ⚠️  WARNING: Size mismatch!")
    print(f"      - Index has: {index_size} vectors")
    print(f"      - Metadata has: {metadata_size} entries")
    print(f"      - Difference: {abs(index_size - metadata_size)}")

# Check metadata IDs
if len(metadata) > 0:
    ids = [entry.get('id') for entry in metadata if 'id' in entry]
    if ids:
        print(f"\n🆔 ID Check:")
        print(f"   - Entries with 'id' field: {len(ids)}/{len(metadata)}")
        
        # Check if IDs are sequential or match indices
        if all(ids[i] == i for i in range(len(ids))):
            print(f"   ✅ IDs are sequential and match array indices")
        else:
            print(f"   ⚠️  IDs may not match array indices (first few: {ids[:5]})")

# Test search functionality
print(f"\n🧪 Testing Search Functionality:")
try:
    # Create a dummy query vector with correct dimension
    dummy_query = np.random.rand(1, index.d).astype(np.float32)
    D, I = index.search(dummy_query, k=min(3, index.ntotal))
    print(f"   ✅ Search test successful")
    print(f"      - Returned {len(I[0])} results")
    print(f"      - Indices: {I[0].tolist()}")
    
    # Verify indices are valid
    if all(0 <= idx < metadata_size for idx in I[0]):
        print(f"   ✅ All returned indices are within metadata bounds")
    else:
        print(f"   ⚠️  WARNING: Some indices may be out of bounds")
        
except Exception as e:
    print(f"   ❌ Search test failed: {e}")

print("\n" + "=" * 60)
print("Verification Complete")
print("=" * 60)

