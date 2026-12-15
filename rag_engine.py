import re
import numpy as np
import pypdf

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False

class LocalRAGEngine:
    def __init__(self):
        self.chunks = []
        self.embeddings = None
        self.model = None
        if EMBEDDINGS_AVAILABLE:
            try:
                # Load a lightweight, high-performance model (~80MB, fast on CPU)
                # It automatically downloads on first run and caches locally
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                print(f"Error loading SentenceTransformer model: {e}")

    def process_pdf(self, pdf_file_path_or_stream):
        """
        Parses a PDF document, splits text into overlapping chunks,
        and computes semantic embeddings locally.
        """
        self.chunks = []
        self.embeddings = None
        
        full_text = ""
        try:
            reader = pypdf.PdfReader(pdf_file_path_or_stream)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return False

        if not full_text.strip():
            print("PDF extracted text is empty.")
            return False

        # Clean extracted text while preserving sentence & paragraph flow
        clean_text = re.sub(r'[ \t]+', ' ', full_text)
        clean_text = re.sub(r'\n{3,}', '\n\n', clean_text).strip()

        # Semantic Sentence-Aware Chunking:
        # Split text by paragraph or sentence boundaries instead of arbitrary character cuts
        raw_sentences = re.split(r'(?<=[.!?\n])\s+', clean_text)
        
        target_chunk_size = 500
        overlap_sentences = 1
        
        current_chunk = []
        current_len = 0
        
        for sentence in raw_sentences:
            s_clean = sentence.strip()
            if not s_clean:
                continue
                
            current_chunk.append(s_clean)
            current_len += len(s_clean) + 1
            
            if current_len >= target_chunk_size:
                chunk_str = " ".join(current_chunk)
                if len(chunk_str) > 40:
                    self.chunks.append(chunk_str)
                # Keep the last sentence for semantic overlap into the next chunk
                current_chunk = current_chunk[-overlap_sentences:] if len(current_chunk) > overlap_sentences else []
                current_len = sum(len(s) + 1 for s in current_chunk)
                
        # Append remaining sentences
        if current_chunk:
            remaining_str = " ".join(current_chunk)
            if len(remaining_str) > 40:
                self.chunks.append(remaining_str)

        if not self.chunks:
            return False

        # Generate local vector embeddings
        if self.model:
            try:
                # Convert list of text chunks to numpy array of vectors
                self.embeddings = self.model.encode(self.chunks, convert_to_numpy=True)
                return True
            except Exception as e:
                print(f"Error computing embeddings: {e}")
                return False
        else:
            print("SentenceTransformer model is not loaded. Cannot index PDF.")
            return False

    def search(self, query, top_k=3):
        """
        Performs vector search using Cosine Similarity on numpy arrays.
        Returns:
            list of dicts containing 'text' and 'score' of matching chunks.
        """
        if not self.chunks or self.embeddings is None or not self.model:
            return []

        try:
            # Get semantic vector for query
            query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
            
            # Calculate cosine similarity: dot(A, B) / (norm(A) * norm(B))
            dot_products = np.dot(self.embeddings, query_embedding)
            norms_embeddings = np.linalg.norm(self.embeddings, axis=1)
            norm_query = np.linalg.norm(query_embedding)
            
            # Avoid division by zero
            norms_embeddings[norms_embeddings == 0] = 1e-10
            if norm_query == 0:
                norm_query = 1e-10
                
            similarities = dot_products / (norms_embeddings * norm_query)
            
            # Sort scores descending and take top_k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                results.append({
                    "text": self.chunks[idx],
                    "score": float(similarities[idx])
                })
            return results
        except Exception as e:
            print(f"Error during RAG semantic search: {e}")
            return []
