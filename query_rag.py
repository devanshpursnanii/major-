#!/usr/bin/env python3
"""
RAG Query Interface for Compliance Graph
Retrieves relevant context from Neo4j and generates answers with citations
"""

import os
import sys
from google import genai
from google.genai import types
from typing import List, Dict, Any
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class ComplianceRAG:
    """RAG system for querying compliance knowledge graph"""
    
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_pass: str, gemini_key: str):
        # Connect to Neo4j
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        
        # Initialize Gemini for embeddings and answer generation
        self.client = genai.Client(api_key=gemini_key)
        self.embedding_model = "gemini-embedding-001"
        self.llm_model = "gemini-2.5-flash"
    
    def close(self):
        self.driver.close()
    
    def get_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for user query using Gemini"""
        result = self.client.models.embed_content(
            model=self.embedding_model,
            contents=[query]
        )
        return result.embeddings[0].values
    
    def vector_search(self, query_embedding: List[float], limit: int = 5) -> List[Dict]:
        """Search for similar obligations and clauses using vector similarity"""
        with self.driver.session() as session:
            # Try vector search (works on Neo4j 5.11+)
            try:
                result = session.run("""
                    CALL db.index.vector.queryNodes('obligation_embeddings', $limit, $query_embedding)
                    YIELD node, score
                    RETURN 
                        id(node) as node_id,
                        'Obligation' as type,
                        node.text as text,
                        score
                    
                    UNION
                    
                    CALL db.index.vector.queryNodes('clause_embeddings', $limit, $query_embedding)
                    YIELD node, score
                    RETURN 
                        id(node) as node_id,
                        'Clause' as type,
                        node.text as text,
                        score
                    
                    ORDER BY score DESC
                    LIMIT $limit
                """, {"query_embedding": query_embedding, "limit": limit})
                
                return [record.data() for record in result]
                
            except Exception as e:
                # Fallback: manual cosine similarity
                print(f"⚠ Vector search failed: {e}")
                print("Using fallback similarity search...")
                return self.fallback_similarity_search(query_embedding, limit)
    
    def fallback_similarity_search(self, query_embedding: List[float], limit: int) -> List[Dict]:
        """Fallback similarity search using manual cosine calculation"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (n)
                WHERE (n:Obligation OR n:Clause) AND n.embedding IS NOT NULL
                WITH n, 
                     reduce(dot = 0.0, i IN range(0, size(n.embedding)-1) | 
                        dot + n.embedding[i] * $query_embedding[i]) as similarity
                RETURN 
                    id(n) as node_id,
                    labels(n)[0] as type,
                    n.text as text,
                    similarity as score
                ORDER BY similarity DESC
                LIMIT $limit
            """, {"query_embedding": query_embedding, "limit": limit})
            
            return [record.data() for record in result]
    
    def get_graph_context(self, node_ids: List[int]) -> List[Dict[str, Any]]:
        """Get full context for retrieved nodes including relationships"""
        with self.driver.session() as session:
            contexts = []
            
            for node_id in node_ids:
                result = session.run("""
                    MATCH (n)
                    WHERE id(n) = $node_id
                    
                    OPTIONAL MATCH (n)-[:HAS_PENALTY]->(p:Penalty)
                    OPTIONAL MATCH (n)<-[:COVERS]-(c:Clause)
                    OPTIONAL MATCH (n)-[:COVERS]->(o:Obligation)
                    OPTIONAL MATCH (s:Section)-[:HAS_OBLIGATION]->(n)
                    OPTIONAL MATCH (pol:Policy)-[:HAS_CLAUSE]->(n)
                    OPTIONAL MATCH (r:Regulation)-[:HAS_SECTION]->(s)
                    
                    RETURN 
                        labels(n)[0] as node_type,
                        n.text as text,
                        r.name as regulation,
                        s.name as section,
                        pol.name as policy,
                        collect(DISTINCT p.text) as penalties,
                        collect(DISTINCT c.text) as covering_clauses,
                        collect(DISTINCT o.text) as covered_obligations
                """, {"node_id": node_id})
                
                record = result.single()
                if record:
                    contexts.append(record.data())
            
            return contexts
    
    def format_context_for_llm(self, contexts: List[Dict]) -> str:
        """Format retrieved context for LLM prompt"""
        formatted = []
        
        for idx, ctx in enumerate(contexts, 1):
            section = []
            section.append(f"[{idx}] {ctx['node_type']}: {ctx['text']}")
            
            if ctx.get('regulation'):
                section.append(f"    Source: {ctx['regulation']} > {ctx['section']}")
            elif ctx.get('policy'):
                section.append(f"    Source: {ctx['policy']}")
            
            if ctx.get('penalties') and any(ctx['penalties']):
                section.append(f"    Penalties: {', '.join(p for p in ctx['penalties'] if p)}")
            
            if ctx.get('covering_clauses') and any(ctx['covering_clauses']):
                section.append(f"    Covered by: {len([c for c in ctx['covering_clauses'] if c])} policy clauses")
            
            if ctx.get('covered_obligations') and any(ctx['covered_obligations']):
                section.append(f"    Covers: {len([o for o in ctx['covered_obligations'] if o])} obligations")
            
            formatted.append('\n'.join(section))
        
        return '\n\n'.join(formatted)
    
    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using Gemini with retrieved context"""
        prompt = f"""You are a regulatory compliance expert. Answer the user's question based ONLY on the provided context from the compliance knowledge graph.

Rules:
1. Use information from the context provided
2. Cite sources using [1], [2], etc. matching the context numbering
3. If context doesn't contain enough information, say so
4. Be specific and accurate

Context from Knowledge Graph:
{context}

User Question: {query}

Answer (with citations):"""
        
        response = self.client.models.generate_content(
            model=self.llm_model,
            contents=prompt
        )
        return response.text
    
    def query(self, user_query: str, top_k: int = 5):
        """Main RAG query pipeline"""
        print(f"\n{'='*80}")
        print(f"QUESTION: {user_query}")
        print(f"{'='*80}\n")
        
        # Step 1: Generate query embedding
        print("🔍 Searching knowledge graph...")
        query_embedding = self.get_query_embedding(user_query)
        
        # Step 2: Vector search
        similar_nodes = self.vector_search(query_embedding, limit=top_k)
        
        if not similar_nodes:
            print("✗ No relevant information found in the graph")
            return
        
        print(f"✓ Found {len(similar_nodes)} relevant items\n")
        
        # Step 3: Get full graph context
        node_ids = [node['node_id'] for node in similar_nodes]
        contexts = self.get_graph_context(node_ids)
        
        # Step 4: Format context
        formatted_context = self.format_context_for_llm(contexts)
        
        # Step 5: Generate answer
        print("💭 Generating answer...\n")
        answer = self.generate_answer(user_query, formatted_context)
        
        # Display results
        print(f"{'='*80}")
        print("ANSWER:")
        print(f"{'='*80}\n")
        print(answer)
        
        print(f"\n{'='*80}")
        print("SOURCES:")
        print(f"{'='*80}\n")
        print(formatted_context)
        print(f"\n{'='*80}\n")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 query_rag.py \"Your question here\"")
        print("\nExample questions:")
        print("  python3 query_rag.py \"What are the requirements for handling customer complaints?\"")
        print("  python3 query_rag.py \"What penalties exist for non-compliance?\"")
        print("  python3 query_rag.py \"How is customer data protected?\"")
        return
    
    query = " ".join(sys.argv[1:])
    
    # Load credentials
    uri = os.getenv('URI')
    username = os.getenv('USERNAME')
    password = os.getenv('PASSWORD')
    gemini_key = os.getenv('GOOGLE_API_KEY')
    
    if not all([uri, username, password, gemini_key]):
        print("✗ Missing environment variables. Check your .env file")
        print("Required: URI, USERNAME, PASSWORD, GOOGLE_API_KEY")
        return
    
    # Execute RAG query
    rag = ComplianceRAG(uri, username, password, gemini_key)
    
    try:
        rag.query(query)
    finally:
        rag.close()


if __name__ == "__main__":
    main()
