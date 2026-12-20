import os
import time
import glob
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

try:
    from google import genai
except ImportError:
    genai = None


class IncidentRAGCopilot:
    """
    Stage-2 Retrieval-Augmented Generation (RAG) Copilot.
    Indexes verified internal SOP runbooks into a local FAISS vector store.
    Includes a similarity threshold guardrail to prevent hallucinations on unknown incidents.
    """

    def __init__(
        self,
        runbooks_dir: str = "data/runbooks",
        embedding_model: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.30
    ):
        self.runbooks_dir = runbooks_dir
        self.similarity_threshold = similarity_threshold
        self.embedder = SentenceTransformer(embedding_model)
        self.documents = []
        self.doc_names = []
        self.index = None
        self._build_vector_index()

        # Optional Gemini API client for natural-language RCA synthesis
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.llm_client = genai.Client(api_key=self.api_key) if (self.api_key and genai) else None

    def _build_vector_index(self) -> None:
        md_files = sorted(glob.glob(os.path.join(self.runbooks_dir, "*.md")))
        if not md_files:
            raise FileNotFoundError(f"No SOP runbook files found in {self.runbooks_dir}")

        for path in md_files:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                self.documents.append(content)
                self.doc_names.append(os.path.basename(path))

        embeddings = self.embedder.encode(self.documents, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype=np.float32)

        # Inner Product on L2-normalized vectors == Cosine Similarity
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def retrieve_sop(self, query_text: str, top_k: int = 1) -> tuple[str, str, float]:
        query_vec = self.embedder.encode([query_text], normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype=np.float32)

        scores, indices = self.index.search(query_vec, top_k)
        best_score = float(scores[0][0])
        best_idx = int(indices[0][0])

        return self.doc_names[best_idx], self.documents[best_idx], round(best_score, 4)

    def generate_rca(self, log_row: dict) -> dict:
        start_time = time.perf_counter()

        query = (
            f"Endpoint: {log_row.get('endpoint')} | "
            f"Status: {log_row.get('status_code')} | "
            f"Latency: {log_row.get('latency_ms')}ms | "
            f"CPU: {log_row.get('cpu_usage')}% | "
            f"Memory: {log_row.get('memory_mb')}MB | "
            f"Log: {log_row.get('message')}"
        )

        source_doc, sop_content, sim_score = self.retrieve_sop(query, top_k=1)

        # Hallucination Guardrail: reject weak matches instead of guessing
        if sim_score < self.similarity_threshold:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "matched_runbook": "NONE (Below Confidence Threshold)",
                "similarity_score": sim_score,
                "rca_response": (
                    "UNKNOWN_INCIDENT: No verified SOP runbook matched this anomaly closely enough. "
                    "Escalating directly to L2 On-Call Engineering to prevent ungrounded remediation."
                ),
                "rag_latency_ms": latency_ms,
                "mode": "guardrail_escalated"
            }

        # Use Gemini LLM if API key is configured; otherwise return grounded SOP synthesis
        if self.llm_client:
            prompt = (
                "You are an SRE Incident Response Copilot. Answer strictly using the provided SOP runbook. "
                "Do not invent commands. Output three concise sections: Root Cause, Immediate Steps, and Risk Check.\n\n"
                f"ANOMALY LOG:\n{query}\n\n"
                f"VERIFIED SOP RUNBOOK ({source_doc}):\n{sop_content}"
            )
            try:
                response = self.llm_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                rca_text = response.text
                mode = "gemini_rag_synthesis"
            except Exception as e:
                rca_text = f"[API Fallback - Grounded SOP]\n\n{sop_content}"
                mode = f"grounded_fallback ({type(e).__name__})"
        else:
            rca_text = f"[Grounded SOP Extraction — No API Key Required]\n\n{sop_content}"
            mode = "local_grounded_rag"

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "matched_runbook": source_doc,
            "similarity_score": sim_score,
            "rca_response": rca_text,
            "rag_latency_ms": latency_ms,
            "mode": mode
        }


if __name__ == "__main__":
    copilot = IncidentRAGCopilot()
    sample_anomaly = {
        "endpoint": "/api/v1/checkout",
        "status_code": 504,
        "latency_ms": 4820.5,
        "cpu_usage": 64.2,
        "memory_mb": 2310.0,
        "message": "ERROR: TimeoutError: QueuePool limit of size 20 overflow 10 reached on /api/v1/checkout"
    }
    print(copilot.generate_rca(sample_anomaly))