import chromadb
from mcp.server.fastmcp import FastMCP
from typing import List
from api.schemas import SourceAttribution, SourceType
from loguru import logger
import sys

logger.remove()
logger.add(sys.stderr, level="INFO")

# Initialize FastMCP server for Vector Search
mcp = FastMCP("VectorSearchServer")

class VectorSearchLogic:
    """Internal logic for ChromaDB operations."""
    def __init__(self, n_results: int = 5):
        self.n_results = n_results
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(name="internal_knowledge")
        self._seed_sample_data()

    def _seed_sample_data(self):
        logger.info("Initializing Vector Database with 20 internal documents...")
        self.collection.add(
            documents=[
                # Fleet & Automotive
                "Internal Memo 2026: Mercedes-Benz has partnered with our firm to supply 500 electric fleet vehicles for Q3 delivery.",
                "Pricing Analysis: A new BMW M3 costs roughly 15% less to maintain internally than our Mercedes fleet vehicles.",
                "Fleet Report 2025: Our Audi e-tron fleet achieved 98.2% uptime with average maintenance cost of $420/month per vehicle.",
                "Procurement Notice: Tesla Model Y units have been approved for the sales team. Delivery expected by August 2026.",

                # AI & Technology
                "Employee Handbook: Model Context Protocol (MCP) is the universal standard we use to connect our AI agents to internal tools and data systems.",
                "Tech Bulletin: LangChain and LangGraph are the approved frameworks for building agentic AI workflows within the organization.",
                "AI Policy 2026: All production AI models must pass a safety review before deployment. Contact the AI Governance Board for approvals.",
                "Infrastructure Update: Our RAG pipeline uses ChromaDB for vector storage and Mistral Large as the primary LLM for answer generation.",

                # HR & Company Culture
                "HR Policy: Remote work is available 3 days a week. All employees must be in-office on Tuesday and Thursday.",
                "Annual Leave Policy: Full-time employees are entitled to 24 days of paid leave per year, plus 10 public holidays.",
                "Employee Benefits: The company provides health insurance, dental coverage, gym membership, and an annual learning budget of $2,000.",

                # Finance & Business
                "Q1 2026 Revenue Report: Total revenue reached $14.2M, a 22% increase year-over-year. SaaS subscriptions contributed 68% of total revenue.",
                "Expense Policy: All business travel must be pre-approved by your department head. Economy class is standard for flights under 6 hours.",
                "Investor Update: Series B funding of $35M was closed in January 2026, led by Sequoia Capital with participation from Accel Partners.",

                # Cybersecurity & Compliance
                "Security Advisory: All employees must enable MFA on their corporate accounts by March 31, 2026. Non-compliance will result in account suspension.",
                "Data Privacy Notice: Customer PII must be encrypted at rest and in transit. GDPR and SOC 2 Type II compliance is mandatory for all services.",

                # Product & Engineering
                "Product Launch: Version 3.0 of our internal analytics dashboard ships on May 15, 2026, featuring real-time KPI tracking and anomaly detection.",
                "Engineering Standards: All backend services must use FastAPI with Pydantic validation. PostgreSQL is the approved primary database.",

                # Sustainability
                "Sustainability Report 2025: The company reduced carbon emissions by 34% compared to 2023 through EV fleet adoption and renewable energy credits.",

                # R&D
                "R&D Memo: The Applied AI team is researching multi-agent orchestration patterns using LangGraph for the next-gen customer support bot."
            ],
            metadatas=[
                {"doc_id": "memo-mb-2026", "category": "fleet"},
                {"doc_id": "pricing-bmw", "category": "fleet"},
                {"doc_id": "fleet-audi-2025", "category": "fleet"},
                {"doc_id": "procurement-tesla-2026", "category": "fleet"},

                {"doc_id": "handbook-mcp", "category": "technology"},
                {"doc_id": "tech-langchain", "category": "technology"},
                {"doc_id": "ai-policy-2026", "category": "technology"},
                {"doc_id": "infra-rag-pipeline", "category": "technology"},

                {"doc_id": "hr-remote-work", "category": "hr"},
                {"doc_id": "hr-annual-leave", "category": "hr"},
                {"doc_id": "hr-benefits", "category": "hr"},

                {"doc_id": "finance-q1-2026", "category": "finance"},
                {"doc_id": "finance-expense-policy", "category": "finance"},
                {"doc_id": "finance-series-b", "category": "finance"},

                {"doc_id": "security-mfa", "category": "security"},
                {"doc_id": "security-data-privacy", "category": "security"},

                {"doc_id": "product-dashboard-v3", "category": "product"},
                {"doc_id": "eng-standards", "category": "engineering"},

                {"doc_id": "sustainability-2025", "category": "sustainability"},

                {"doc_id": "rd-multi-agent", "category": "research"}
            ],
            ids=[f"doc{i}" for i in range(1, 21)]
        )

    def search(self, query: str, relevance_threshold: float = 1.5) -> List[SourceAttribution]:
        logger.info(f"Querying Vector DB for: '{query}'")
        results = self.collection.query(
            query_texts=[query],
            n_results=self.n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        sources = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]
            logger.info(f"  ChromaDB returned {len(docs)} results. Distances: {[f'{d:.4f}' for d in distances]}")
            for doc, meta, dist in zip(docs, metas, distances):
                logger.info(f"  Result: doc_id={meta.get('doc_id')} | distance={dist:.4f} | pass={dist <= relevance_threshold}")
                if dist <= relevance_threshold:
                    sources.append(SourceAttribution(
                        url_or_doc_id=meta.get("doc_id", "Unknown ID"),
                        snippet=doc,
                        source_type=SourceType.VECTOR
                    ))
                else:
                    logger.warning(f"  Filtered out (distance {dist:.4f} > threshold {relevance_threshold})")
        else:
            logger.warning("  ChromaDB returned NO results at all!")
        
        logger.info(f"Returning {len(sources)} relevant sources (threshold={relevance_threshold})")
        return sources

# Initialize the logic
logic = VectorSearchLogic()

@mcp.tool()
def vector_search(query: str) -> List[dict]:
    """
    Queries the internal vector database for relevant company documents.
    """
    results = logic.search(query)
    return [r.model_dump() for r in results]

if __name__ == "__main__":
    # Start the MCP server via stdio
    mcp.run(transport="stdio")
