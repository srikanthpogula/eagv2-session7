"""Rebuild FAISS index from existing metadata using nomic-embed-text embeddings"""
import json
import faiss
import numpy as np
from pathlib import Path
import requests
from tqdm import tqdm
import sys

ROOT = Path(__file__).parent.resolve()
INDEX_FILE = ROOT / "faiss_index" / "index.bin"
METADATA_FILE = ROOT / "faiss_index" / "metadata.json"

EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
EXPECTED_DIM = 768

def get_embedding(text: str) -> np.ndarray:
    """Get embedding for text from the embedding API."""
    try:
        response = requests.post(
            EMBED_URL, 
            json={"model": EMBED_MODEL, "prompt": text}, 
            timeout=60
        )
        response.raise_for_status()
        embedding_data = response.json()
        embedding = np.array(embedding_data.get("embedding", []), dtype=np.float32)
        if len(embedding) == 0:
            raise ValueError("Empty embedding returned from API")
        return embedding
    except requests.RequestException as e:
        print(f"ERROR: Failed to get embedding: {e}")
        raise
    except (KeyError, ValueError) as e:
        print(f"ERROR: Invalid embedding response: {e}")
        raise

def rebuild_index():
    """Rebuild FAISS index from metadata using nomic-embed-text."""
    
    print("=" * 60)
    print("Rebuilding FAISS Index from Metadata")
    print("=" * 60)
    
    # Check if metadata exists
    if not METADATA_FILE.exists():
        print(f"ERROR: Metadata file not found: {METADATA_FILE}")
        return False
    
    # Load metadata
    print(f"\nLoading metadata from {METADATA_FILE}...")
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    print(f"   OK: Loaded {len(metadata)} entries")
    
    # Check metadata structure
    if len(metadata) == 0:
        print("ERROR: Metadata is empty")
        return False
    
    first_entry = metadata[0]
    if 'text_snippet' not in first_entry:
        print("ERROR: Metadata doesn't have 'text_snippet' field")
        print(f"   Available keys: {list(first_entry.keys())}")
        return False
    
    # Create new index with expected dimension
    print(f"\nCreating new FAISS index with dimension {EXPECTED_DIM}...")
    index = faiss.IndexFlatL2(EXPECTED_DIM)
    
    # Generate embeddings for all entries
    print(f"\nGenerating embeddings using {EMBED_MODEL}...")
    embeddings = []
    valid_entries = []
    
    for i, entry in enumerate(tqdm(metadata, desc="Embedding")):
        text = entry.get('text_snippet', '')
        if not text or len(text.strip()) == 0:
            print(f"\nWarning: Entry {i} has empty text_snippet, skipping")
            continue
        
        try:
            embedding = get_embedding(text)
            
            # Verify dimension
            if len(embedding) != EXPECTED_DIM:
                print(f"\nWarning: Entry {i} has dimension {len(embedding)}, expected {EXPECTED_DIM}")
                continue
            
            embeddings.append(embedding)
            valid_entries.append(i)
            
        except Exception as e:
            print(f"\nWarning: Failed to embed entry {i}: {e}")
            continue
    
    if len(embeddings) == 0:
        print("ERROR: No valid embeddings generated")
        return False
    
    print(f"\nOK: Generated {len(embeddings)} embeddings")
    
    # Add embeddings to index
    print(f"\nAdding embeddings to FAISS index...")
    embeddings_array = np.stack(embeddings)
    index.add(embeddings_array)
    
    print(f"   OK: Index now has {index.ntotal} vectors")
    print(f"   OK: Index dimension: {index.d}")
    
    # Backup old index if it exists
    if INDEX_FILE.exists():
        backup_file = INDEX_FILE.with_suffix('.bin.old')
        print(f"\nBacking up old index to {backup_file}...")
        import shutil
        shutil.copy2(INDEX_FILE, backup_file)
        print(f"   OK: Backup created")
    
    # Save new index
    print(f"\nSaving new index to {INDEX_FILE}...")
    faiss.write_index(index, str(INDEX_FILE))
    print(f"   OK: Index saved")
    
    # Verify the saved index
    print(f"\nVerifying saved index...")
    verify_index = faiss.read_index(str(INDEX_FILE))
    print(f"   OK: Verification successful:")
    print(f"      - Dimension: {verify_index.d}")
    print(f"      - Vectors: {verify_index.ntotal}")
    
    # Check consistency with metadata
    print(f"\nConsistency Check:")
    print(f"   - Index vectors: {verify_index.ntotal}")
    print(f"   - Metadata entries: {len(metadata)}")
    print(f"   - Valid entries processed: {len(valid_entries)}")
    
    if verify_index.ntotal == len(metadata):
        print(f"   OK: Index size matches metadata size")
    else:
        print(f"   Note: Some entries may have been skipped")
    
    print("\n" + "=" * 60)
    print("Index rebuild complete!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        success = rebuild_index()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

