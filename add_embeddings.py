#!/usr/bin/env python3
"""
Add vector embeddings to existing Neo4j graph nodes for RAG
Uses Gemini text-embedding-004 model for embedding generation
"""

import os
import time
from google import genai
from google.genai import types
from typing import List, Dict
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class EmbeddingManager:
    """Manages embedding generation and storage in Neo4j"""
    
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_pass: str, gemini_key: str):
        # Connect to Neo4j
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        print(f"✓ Connected to Neo4j at {neo4j_uri}")
        
        # Setup Gemini API
        self.client = genai.Client(api_key=gemini_key)
        self.embedding_model = "gemini-embedding-001"
        print(f"✓ Gemini API configured ({self.embedding_model}, 3072 dimensions)")
    
    def close(self):
        self.driver.close()
    
    def get_text_nodes(self) -> List[Dict]:
        """Get all Obligation and Clause nodes that need embeddings"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (n)
                WHERE (n:Obligation OR n:Clause) AND n.text IS NOT NULL
                RETURN 
                    id(n) as node_id, 
                    labels(n)[0] as label,
                    n.text as text
            """)
            nodes = [record.data() for record in result]
        
        print(f"✓ Found {len(nodes)} nodes to embed")
        return nodes
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding using Gemini text-embedding-004"""
        result = self.client.models.embed_content(
            model=self.embedding_model,
            contents=[text]
        )
        return result.embeddings[0].values
    
    def add_embedding_to_node(self, node_id: int, embedding: List[float]):
        """Store embedding in Neo4j node"""
        with self.driver.session() as session:
            session.run("""
                MATCH (n)
                WHERE id(n) = $node_id
                SET n.embedding = $embedding
            """, {"node_id": node_id, "embedding": embedding})
    
    def create_vector_indexes(self):
        """Create vector indexes for semantic search"""
        with self.driver.session() as session:
            # Check Neo4j version and capabilities
            try:
                # Create vector index for Obligations
                session.run("""
                    CREATE VECTOR INDEX obligation_embeddings IF NOT EXISTS
                    FOR (o:Obligation) ON (o.embedding)
                    OPTIONS {indexConfig: {
                        `vector.dimensions`: 3072,
                        `vector.similarity_function`: 'cosine'
                    }}
                """)
                print("✓ Created vector index for Obligations")
            except Exception as e:
                print(f"⚠ Vector index creation: {e}")
                print("  (Indexes may already exist or need Neo4j 5.11+)")
            
            try:
                # Create vector index for Clauses
                session.run("""
                    CREATE VECTOR INDEX clause_embeddings IF NOT EXISTS
                    FOR (c:Clause) ON (c.embedding)
                    OPTIONS {indexConfig: {
                        `vector.dimensions`: 3072,
                        `vector.similarity_function`: 'cosine'
                    }}
                """)
                print("✓ Created vector index for Clauses")
            except Exception as e:
                print(f"⚠ Vector index setup: {e}")
    
    def process_all_nodes(self):
        """Generate and store embeddings for all nodes"""
        nodes = self.get_text_nodes()
        
        print("\nGenerating embeddings...")
        for idx, node in enumerate(nodes, 1):
            try:
                # Generate embedding
                embedding = self.generate_embedding(node['text'])
                
                # Store in Neo4j
                self.add_embedding_to_node(node['node_id'], embedding)
                
                print(f"  [{idx}/{len(nodes)}] ✓ {node['label']}: {node['text'][:60]}...")
                
                # Rate limiting for Gemini API (avoid 429 errors)
                time.sleep(1)
                
            except Exception as e:
                print(f"  [{idx}/{len(nodes)}] ✗ Error: {e}")
        
        print("\n✓ All embeddings generated and stored")


def main():
    print("=" * 80)
    print("NEO4J GRAPH EMBEDDING SETUP")
    print("=" * 80 + "\n")
    
    # Load credentials
    uri = os.getenv('URI')
    username = os.getenv('USERNAME')
    password = os.getenv('PASSWORD')
    gemini_key = os.getenv('GOOGLE_API_KEY')
    
    if not all([uri, username, password]):
        print("✗ Missing Neo4j credentials in .env file")
        return
    
    if not gemini_key:
        print("✗ Missing GOOGLE_API_KEY in .env file")
        return
    
    # Process embeddings
    manager = EmbeddingManager(uri, username, password, gemini_key)
    
    try:
        # Add embeddings to all nodes
        manager.process_all_nodes()
        
        # Create vector indexes
        print("\nCreating vector indexes...")
        manager.create_vector_indexes()
        
        print("\n" + "=" * 80)
        print("✓ EMBEDDING SETUP COMPLETE")
        print("=" * 80)
        print("\nYour graph is now RAG-ready!")
        print("Next step: python3 query_rag.py \"Your question here\"")
        
    finally:
        manager.close()


if __name__ == "__main__":
    main()
