# ir_retriever.py
# TF-IDF retriever supporting both plain text and PDF files
import os
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

try:
    import PyPDF2
except ImportError:
    raise ImportError("PyPDF2 is required for PDF support. Run: pip install PyPDF2")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class SimpleIR:
    def __init__(self):
        self.docs = []
        self.paths = []
        self._vectorizer = None
        self._matrix = None
        self._load_docs()

    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text content from a PDF file."""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
        return text

    def _load_docs(self):
        """Load documents from both .txt and .pdf files in the data directory."""
        self.docs = []
        self.paths = []
        
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR, exist_ok=True)
            print(f"Created data directory at: {DATA_DIR}")
            return

        for fn in os.listdir(DATA_DIR):
            file_path = os.path.join(DATA_DIR, fn)
            text = ""
            
            # Handle PDF files
            if fn.lower().endswith('.pdf'):
                text = self._extract_text_from_pdf(file_path)
                if not text.strip():
                    print(f"Warning: No text extracted from {fn}")
                    continue
            
            # Handle text files
            elif fn.lower().endswith('.txt'):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                except Exception as e:
                    print(f"Error reading text file {fn}: {e}")
                    continue
            
            else:
                continue  # Skip unsupported file types
            
            # Split into paragraphs
            if text:
                # Split by double newlines or single newlines for better chunking
                paras = [p.strip() for p in text.split('\n\n') if p.strip()]
                
                # If no double newlines found, try single newlines
                if len(paras) <= 1:
                    paras = [p.strip() for p in text.split('\n') if p.strip() and len(p.strip()) > 50]
                
                for i, para in enumerate(paras):
                    # Skip very short paragraphs
                    if len(para) > 30:
                        self.docs.append(para)
                        self.paths.append(f"{fn}#p{i}")

        print(f"Loaded {len(self.docs)} passages from {len(set([p.split('#')[0] for p in self.paths]))} files")

        if self.docs:
            self._vectorizer = TfidfVectorizer(
                stop_words='english', 
                max_features=5000,
                min_df=1,
                max_df=0.95
            )
            self._matrix = self._vectorizer.fit_transform(self.docs)
        else:
            print("No documents loaded. Add .txt or .pdf files to the data/ directory.")

    def retrieve(self, query: str, topk: int = 5) -> List[Tuple[str, float]]:
        """Retrieve top-k most relevant passages for a given query."""
        if not self.docs or self._matrix is None:
            self._load_docs()
        
        if not self.docs:
            return []

        qv = self._vectorizer.transform([query])
        sims = linear_kernel(qv, self._matrix).flatten()
        top_idxs = sims.argsort()[::-1][:topk]
        results = [(self.docs[i], float(sims[i])) for i in top_idxs if sims[i] > 0]
        return results

    def reload_docs(self):
        """Reload all documents from the data directory."""
        self._load_docs()


if __name__ == '__main__':
    ir = SimpleIR()
    print("\nTesting retrieval:")
    results = ir.retrieve('what is photosynthesis', topk=3)
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n{i}. Score: {score:.4f}")
        print(f"   {doc[:200]}...")