"""Check FAISS index properties using the same imports as example3.py"""
import sys
import json
from pathlib import Path

try:
    import faiss
    import numpy as np
    
    ROOT = Path(__file__).parent.resolve()
    INDEX_FILE = ROOT / "faiss_index" / "index.bin"
    METADATA_FILE = ROOT / "faiss_index" / "metadata.json"
    
    print("=" * 60)
    print("FAISS Index Verification")
    print("=" * 60)
    
    # Load index
    index = faiss.read_index(str(INDEX_FILE))
    print(f"\n✅ Index loaded successfully")
    print(f"   - Type: {type(index).__name__}")
    print(f"   - Dimension: {index.d}")
    print(f"   - Number of vectors: {index.ntotal}")
    print(f"   - Is trained: {index.is_trained}")
    
    # Check dimension
    EXPECTED_DIM = 768  # nomic-embed-text dimension
    if index.d == EXPECTED_DIM:
        print(f"   ✅ Dimension {index.d} matches expected (nomic-embed-text)")
    else:
        print(f"   ⚠️  Dimension {index.d} does NOT match expected {EXPECTED_DIM}")
    
    # Load metadata
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    print(f"\n📄 Metadata loaded successfully")
    print(f"   - Total entries: {len(metadata)}")
    
    # Compare sizes
    print(f"\n🔍 Consistency Check:")
    if index.ntotal == len(metadata):
        print(f"   ✅ Index size ({index.ntotal}) matches metadata size ({len(metadata)})")
    else:
        print(f"   ⚠️  MISMATCH: Index has {index.ntotal} vectors, metadata has {len(metadata)} entries")
    
    # Test search
    print(f"\n🧪 Testing Search:")
    try:
        dummy_query = np.random.rand(1, index.d).astype(np.float32)
        D, I = index.search(dummy_query, k=min(3, index.ntotal))
        print(f"   ✅ Search works - returned {len(I[0])} results")
        print(f"   - Indices: {I[0].tolist()}")
        
        # Check if indices are valid
        if all(0 <= idx < len(metadata) for idx in I[0]):
            print(f"   ✅ All indices are within metadata bounds")
        else:
            invalid = [idx for idx in I[0] if idx >= len(metadata)]
            print(f"   ⚠️  Invalid indices: {invalid}")
    except Exception as e:
        print(f"   ❌ Search failed: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Verification Complete")
    print("=" * 60)
    
except ImportError as e:
    print(f"❌ Cannot import required modules: {e}")
    print("   Please install: pip install faiss-cpu (or faiss-gpu)")
    sys.exit(1)
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

