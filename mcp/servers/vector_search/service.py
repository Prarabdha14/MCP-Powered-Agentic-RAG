import chromadb
from typing import List
from api.schemas import SourceAttribution, SourceType
from loguru import logger

class VectorSearchService:
    """
    Simulates an MCP Server that provides internal vector document search.
    """
    def __init__(self, n_results: int = 2):
        self.n_results = n_results
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(name="internal_knowledge")
        
        self._seed_sample_data()

    def _seed_sample_data(self):
        """Injects sample data so we don't have an empty database!"""
        logger.info("Initializing Vector Database with sample internal documents...")
        self.collection.add(
            documents=[
                "Internal Memo 2026: Mercedes-Benz has partnered with our firm to supply 500 electric fleet vehicles.",
                "Employee Handbook: Model Context Protocol (MCP) is the universal standard we use to connect our AI agents to internal systems.",
                "Pricing: A new BMW M3 costs roughly 15% less to maintain internally than our Mercedes fleet."
            ],
            metadatas=[
                {"doc_id": "memo-mb-2026"}, 
                {"doc_id": "handbook-ai"},
                {"doc_id": "pricing-bmw"}
            ],
            ids=["doc1", "doc2", "doc3"]
        )

    def search(self, query: str) -> List[SourceAttribution]:
        """Queries the vector database for relevant internal chunks."""
        logger.info(f"Querying Vector DB for: '{query}'")
        
        results = self.collection.query(
            query_texts=[query],
            n_results=self.n_results
        )
        
        sources = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            
            for doc, meta in zip(docs, metas):
                source = SourceAttribution(
                    url_or_doc_id=meta.get("doc_id", "Unknown ID"),
                    snippet=doc,
                    source_type=SourceType.VECTOR
                )
                sources.append(source)
                
        return sources
