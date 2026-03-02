#!/usr/bin/env python3
"""
Neo4j Graph Ingestion Script for Regulation and Policy Compliance
Parses PDFs and creates a compliance knowledge graph
"""

import os
import logging
import re
import json
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
from neo4j import GraphDatabase
import pdfplumber
from google import genai

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Neo4jGraphManager:
    """Manages Neo4j connection and graph operations"""
    
    def __init__(self, uri: str, username: str, password: str):
        """Initialize Neo4j connection"""
        try:
            self.driver = GraphDatabase.driver(uri, auth=(username, password))
            self.driver.verify_connectivity()
            logger.info(f"✓ Successfully connected to Neo4j at {uri}")
        except Exception as e:
            logger.error(f"✗ Failed to connect to Neo4j: {e}")
            raise
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()
            logger.info("✓ Neo4j connection closed")
    
    def execute_query(self, query: str, parameters: Dict = None) -> List[Dict]:
        """Execute Cypher query and return results"""
        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            records = [record.data() for record in result]
            return records
    
    def clear_graph(self):
        """Clear all nodes and relationships from the graph"""
        query = "MATCH (n) DETACH DELETE n"
        logger.info("✓ Cleared existing graph data")
        self.execute_query(query)
    
    def create_constraints(self):
        """Create uniqueness constraints for the graph schema"""
        constraints = [
            "CREATE CONSTRAINT regulation_name IF NOT EXISTS FOR (r:Regulation) REQUIRE r.name IS UNIQUE",
            "CREATE CONSTRAINT policy_name IF NOT EXISTS FOR (p:Policy) REQUIRE p.name IS UNIQUE",
        ]
        
        for constraint in constraints:
            try:
                self.execute_query(constraint)
            except Exception as e:
                pass


class PDFParser:
    """Parse PDF documents to extract text content using pdfplumber and Gemini AI"""
    
    def __init__(self, gemini_api_key: str = None):
        """Initialize with Gemini API key"""
        self.gemini_client = None
        self.gemini_model = None
        if gemini_api_key:
            try:
                self.gemini_client = genai.Client(api_key=gemini_api_key)
                self.gemini_model = 'gemini-2.5-flash-lite'
                logger.info("✓ Gemini AI initialized for intelligent extraction")
            except Exception as e:
                logger.warning(f"Could not initialize Gemini: {e}. Falling back to keyword extraction.")
    
    @staticmethod
    def extract_text_from_pdf(pdf_path: str, max_pages: int = None) -> str:
        """Extract text from PDF file using pdfplumber (better layout preservation)"""
        logger.info(f"Reading PDF: {pdf_path}")
        try:
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)
                pages_to_read = min(max_pages, total_pages) if max_pages else total_pages
                
                logger.info(f"Extracting text from {pages_to_read} of {total_pages} pages")
                
                for page_num in range(pages_to_read):
                    page = pdf.pages[page_num]
                    page_text = page.extract_text(layout=True)  # Preserve layout
                    if page_text:
                        text += page_text + "\n\n"
            
            logger.info(f"✓ Extracted {len(text)} characters from PDF")
            return text
        except Exception as e:
            logger.error(f"✗ Error reading PDF {pdf_path}: {e}")
            return ""
    
    def extract_regulations_from_text(self, text: str) -> List[Dict[str, Any]]:
        """Extract regulation obligations from text using Gemini AI"""
        if self.gemini_client:
            return self._extract_regulations_with_gemini(text)
        else:
            return self._extract_regulations_keyword_based(text)
    
    def _extract_regulations_with_gemini(self, text: str) -> List[Dict[str, Any]]:
        """Use Gemini AI to intelligently extract regulatory obligations"""
        logger.info("Using Gemini AI for intelligent obligation extraction...")
        
        # Take first 30k characters to avoid context limits
        text_chunk = text[:30000]
        
        prompt = f"""You are a regulatory compliance expert. Extract ALL regulatory obligations from this RBI banking regulation document.

An obligation is a requirement that banks/institutions MUST follow (containing words like: must, shall, should, required, advised, ensure).

For each obligation found:
1. Extract the complete sentence or requirement
2. Identify if there's a penalty mentioned

Return ONLY valid JSON array format (no markdown, no code blocks):
[
  {{"text": "obligation text here", "penalty": "penalty text or null"}},
  ...
]

Document text:
{text_chunk}
"""
        
        try:
            response = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=prompt
            )
            time.sleep(2)  # Rate limiting: wait 2 seconds to avoid 403 errors
            
            result_text = response.text.strip()
            
            # Remove markdown code blocks if present
            result_text = re.sub(r'^```json\s*', '', result_text)
            result_text = re.sub(r'```\s*$', '', result_text)
            result_text = result_text.strip()
            
            obligations = json.loads(result_text)
            
            # Validate and clean
            valid_obligations = []
            for obl in obligations:
                if isinstance(obl, dict) and 'text' in obl:
                    valid_obligations.append({
                        'text': obl['text'],
                        'penalty': obl.get('penalty') or 'Regulatory penalties may apply for non-compliance'
                    })
            
            logger.info(f"✓ Gemini extracted {len(valid_obligations)} obligations")
            return valid_obligations[:15]
            
        except Exception as e:
            logger.warning(f"Gemini extraction failed: {e}. Falling back to keyword method.")
            return self._extract_regulations_keyword_based(text)
    
    def _extract_regulations_keyword_based(self, text: str) -> List[Dict[str, Any]]:
        """Fallback: keyword-based extraction"""
        logger.info("Using keyword-based extraction (fallback)...")
        obligations = []
        
        text = re.sub(r'\s+', ' ', text)
        sentences = re.split(r'[.!]\s+', text)
        
        obligation_keywords = [
            'banks should', 'banks shall', 'banks must', 'banks may',
            'bank should', 'bank shall', 'bank must',
            'it is mandatory', 'it is essential', 'it is required',
            'required to', 'ensure that', 'advised to'
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(keyword in sentence.lower() for keyword in obligation_keywords):
                if 30 < len(sentence) < 400:
                    obligations.append({
                        'text': sentence,
                        'penalty': 'Regulatory penalties may apply for non-compliance'
                    })
        
        logger.info(f"✓ Extracted {len(obligations)} obligations (keyword method)")
        return obligations[:15]
    
    def extract_policy_clauses_from_text(self, text: str) -> List[Dict[str, Any]]:
        """Extract policy clauses from text using Gemini AI"""
        if self.gemini_client:
            return self._extract_clauses_with_gemini(text)
        else:
            return self._extract_clauses_keyword_based(text)
    
    def _extract_clauses_with_gemini(self, text: str) -> List[Dict[str, Any]]:
        """Use Gemini AI to intelligently extract policy clauses"""
        logger.info("Using Gemini AI for intelligent clause extraction...")
        
        # Take first 30k characters
        text_chunk = text[:30000]
        
        prompt = f"""You are a data privacy policy expert. Extract ALL policy clauses and commitments from this privacy policy document.

A clause is a statement about what the company does, collects, protects, or requires regarding data/privacy/employees.

Look for statements about:
- Data collection and processing
- Privacy protections
- Employee obligations
- Data security measures
- Consent requirements
- Rights and procedures

Return ONLY valid JSON array format (no markdown, no code blocks):
[
  {{"text": "clause text here"}},
  ...
]

Document text:
{text_chunk}
"""
        
        try:
            response = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=prompt
            )
            time.sleep(2)  # Rate limiting: wait 2 seconds to avoid 403 errors
            
            result_text = response.text.strip()
            
            # Remove markdown code blocks if present
            result_text = re.sub(r'^```json\s*', '', result_text)
            result_text = re.sub(r'```\s*$', '', result_text)
            result_text = result_text.strip()
            
            clauses = json.loads(result_text)
            
            # Validate and clean
            valid_clauses = []
            for clause in clauses:
                if isinstance(clause, dict) and 'text' in clause:
                    valid_clauses.append({'text': clause['text']})
            
            logger.info(f"✓ Gemini extracted {len(valid_clauses)} clauses")
            return valid_clauses[:15]
            
        except Exception as e:
            logger.warning(f"Gemini extraction failed: {e}. Falling back to keyword method.")
            return self._extract_clauses_keyword_based(text)
    
    def _extract_clauses_keyword_based(self, text: str) -> List[Dict[str, Any]]:
        """Fallback: keyword-based extraction"""
        logger.info("Using keyword-based extraction (fallback)...")
        clauses = []
        
        text = re.sub(r'\s+', ' ', text)
        sentences = re.split(r'[.!]\s+', text)
        
        policy_keywords = [
            'prosus', 'company', 'policy', 'we collect', 'we process',
            'personal data', 'privacy', 'employee', 'data protection',
            'consent', 'confidential', 'secure', 'information'
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(keyword in sentence.lower() for keyword in policy_keywords):
                if 30 < len(sentence) < 400:
                    clauses.append({'text': sentence})
        
        logger.info(f"✓ Extracted {len(clauses)} clauses (keyword method)")
        return clauses[:15]


class GraphDataIngestion:
    """Handles data ingestion into Neo4j graph"""
    
    def __init__(self, graph_manager: Neo4jGraphManager):
        self.graph = graph_manager
    
    def create_regulation_graph(self, regulation_data: Dict[str, Any]):
        """Create regulation nodes and relationships"""
        logger.info(f"✓ Creating regulation: {regulation_data['name']}")
        
        # Create Regulation node
        query = """
        CREATE (r:Regulation {name: $name, source: $source})
        RETURN r
        """
        self.graph.execute_query(query, {
            'name': regulation_data['name'],
            'source': regulation_data['source']
        })
        
        # Create Section nodes and relationships
        sections_count = len(regulation_data.get('sections', []))
        obligations_count = sum(len(s.get('obligations', [])) for s in regulation_data.get('sections', []))
        logger.info(f"  ├─ {sections_count} sections, {obligations_count} obligations")
        
        for section in regulation_data.get('sections', []):
            query = """
            MATCH (r:Regulation {name: $reg_name})
            CREATE (s:Section {name: $section_name, text: $section_text})
            CREATE (r)-[:HAS_SECTION]->(s)
            RETURN s
            """
            self.graph.execute_query(query, {
                'reg_name': regulation_data['name'],
                'section_name': section['name'],
                'section_text': section['text']
            })
            
            # Create Obligation nodes for this section
            for obligation in section.get('obligations', []):
                query = """
                MATCH (s:Section {name: $section_name})
                CREATE (o:Obligation {text: $obligation_text})
                CREATE (s)-[:HAS_OBLIGATION]->(o)
                RETURN o
                """
                result = self.graph.execute_query(query, {
                    'section_name': section['name'],
                    'obligation_text': obligation['text']
                })
                
                # Create Penalty if applicable
                if obligation.get('penalty'):
                    query = """
                    MATCH (o:Obligation {text: $obligation_text})
                    CREATE (p:Penalty {text: $penalty_text})
                    CREATE (o)-[:HAS_PENALTY]->(p)
                    RETURN p
                    """
                    self.graph.execute_query(query, {
                        'obligation_text': obligation['text'],
                        'penalty_text': obligation['penalty']
                    })
    
    def create_policy_graph(self, policy_data: Dict[str, Any]):
        """Create policy nodes and relationships"""
        logger.info(f"✓ Creating policy: {policy_data['name']}")
        
        # Create Policy node
        query = """
        CREATE (p:Policy {name: $name, source: $source})
        RETURN p
        """
        self.graph.execute_query(query, {
            'name': policy_data['name'],
            'source': policy_data['source']
        })
        
        # Create Clause nodes
        clauses_count = len(policy_data.get('clauses', []))
        logger.info(f"  └─ {clauses_count} clauses")
        
        for clause in policy_data.get('clauses', []):
            query = """
            MATCH (p:Policy {name: $policy_name})
            CREATE (c:Clause {text: $clause_text})
            CREATE (p)-[:HAS_CLAUSE]->(c)
            RETURN c
            """
            self.graph.execute_query(query, {
                'policy_name': policy_data['name'],
                'clause_text': clause['text']
            })
    
    def create_compliance_links(self, links: List[Dict[str, Any]]):
        """Create COVERS or MISSES relationships between clauses and obligations"""
        logger.info(f"✓ Created {len(links)} compliance links")
        
        for link in links:
            relationship = "COVERS" if link['covers'] else "MISSES"
            query = f"""
            MATCH (c:Clause {{text: $clause_text}})
            MATCH (o:Obligation {{text: $obligation_text}})
            CREATE (c)-[:{relationship}]->(o)
            RETURN c, o
            """
            self.graph.execute_query(query, {
                'clause_text': link['clause_text'],
                'obligation_text': link['obligation_text']
            })


class ComplianceAnalysis:
    """Analyze compliance gaps in the graph"""
    
    def __init__(self, graph_manager: Neo4jGraphManager):
        self.graph = graph_manager
    
    def find_uncovered_obligations(self) -> List[Dict[str, Any]]:
        """Find all obligations NOT covered by any policy clause"""
        logger.info("=" * 80)
        logger.info("COMPLIANCE GAP ANALYSIS: Finding uncovered obligations")
        logger.info("=" * 80)
        
        query = """
        MATCH (o:Obligation)
        WHERE NOT (o)<-[:COVERS]-(:Clause)
        OPTIONAL MATCH (s:Section)-[:HAS_OBLIGATION]->(o)
        OPTIONAL MATCH (r:Regulation)-[:HAS_SECTION]->(s)
        RETURN 
            r.name as regulation,
            s.name as section,
            o.text as obligation,
            EXISTS((o)<-[:MISSES]-(:Clause)) as explicitly_missed
        ORDER BY regulation, section
        """
        
        results = self.graph.execute_query(query)
        
        logger.info(f"\n{'=' * 80}")
        logger.info(f"FOUND {len(results)} UNCOVERED OBLIGATIONS:")
        logger.info(f"{'=' * 80}\n")
        
        for idx, record in enumerate(results, 1):
            logger.info(f"{idx}. Regulation: {record['regulation']}")
            logger.info(f"   Section: {record['section']}")
            logger.info(f"   Obligation: {record['obligation']}")
            logger.info(f"   Explicitly Missed: {record['explicitly_missed']}")
            logger.info("-" * 80)
        
        return results
    
    def get_graph_statistics(self):
        """Get overall graph statistics"""
        logger.info("\n" + "=" * 80)
        logger.info("GRAPH STATISTICS")
        logger.info("=" * 80)
        
        stats_query = """
        MATCH (n)
        RETURN labels(n)[0] as node_type, count(n) as count
        ORDER BY count DESC
        """
        
        node_stats = self.graph.execute_query(stats_query)
        logger.info("\nNode Counts:")
        for stat in node_stats:
            logger.info(f"  {stat['node_type']}: {stat['count']}")
        
        rel_query = """
        MATCH ()-[r]->()
        RETURN type(r) as relationship_type, count(r) as count
        ORDER BY count DESC
        """
        
        rel_stats = self.graph.execute_query(rel_query)
        logger.info("\nRelationship Counts:")
        for stat in rel_stats:
            logger.info(f"  {stat['relationship_type']}: {stat['count']}")
        
        logger.info("=" * 80 + "\n")


def prepare_sample_data():
    """Prepare baseline sample data (ensures graph has data even if PDF parsing fails)"""
    
    regulation_data = {
        'name': 'RBI Customer Service Regulations',
        'source': 'reg.pdf',
        'sections': [
            {
                'name': 'Customer Complaint Resolution',
                'text': 'Requirements for handling customer complaints',
                'obligations': [
                    {
                        'text': 'Banks should ensure prompt resolution of complaints within 30 days',
                        'penalty': 'Non-compliance may result in regulatory action and penalties'
                    },
                    {
                        'text': 'Banks must maintain a comprehensive complaint tracking system',
                        'penalty': 'Failure to maintain records may attract monetary penalties'
                    }
                ]
            },
            {
                'name': 'Customer Data Protection',
                'text': 'Requirements for protecting customer data',
                'obligations': [
                    {
                        'text': 'Banks must ensure confidentiality of customer information at all times',
                        'penalty': 'Breach of confidentiality may result in severe penalties'
                    }
                ]
            }
        ]
    }
    
    policy_data = {
        'name': 'Prosus Human Resources Data Privacy Policy',
        'source': 'policy.pdf',
        'clauses': [
            {'text': 'All customer complaints will be resolved within 30 business days'},
            {'text': 'The Company maintains a digital complaint tracking system updated in real-time'},
            {'text': 'Customer data is protected using industry-standard encryption methods'}
        ]
    }
    
    compliance_links = [
        {
            'clause_text': 'All customer complaints will be resolved within 30 business days',
            'obligation_text': 'Banks should ensure prompt resolution of complaints within 30 days',
            'covers': True
        },
        {
            'clause_text': 'The Company maintains a digital complaint tracking system updated in real-time',
            'obligation_text': 'Banks must maintain a comprehensive complaint tracking system',
            'covers': True
        },
        {
            'clause_text': 'Customer data is protected using industry-standard encryption methods',
            'obligation_text': 'Banks must ensure confidentiality of customer information at all times',
            'covers': True
        }
    ]
    
    return regulation_data, policy_data, compliance_links


def enhance_with_parsed_pdf_data(pdf_parser: PDFParser):
    """Parse actual PDFs and extract additional data using Gemini AI"""
    logger.info("\n" + "=" * 80)
    logger.info("PARSING PDF DOCUMENTS WITH AI")
    logger.info("=" * 80 + "\n")
    
    # Parse regulation PDF (first 20 pages)
    reg_text = pdf_parser.extract_text_from_pdf('reg.pdf', max_pages=20)
    reg_obligations = pdf_parser.extract_regulations_from_text(reg_text)
    
    # Parse policy PDF (all pages)
    policy_text = pdf_parser.extract_text_from_pdf('policy.pdf')
    policy_clauses = pdf_parser.extract_policy_clauses_from_text(policy_text)
    
    return reg_obligations, policy_clauses


def main():
    """Main execution function"""
    logger.info("=" * 80)
    logger.info("NEO4J COMPLIANCE GRAPH INGESTION STARTED")
    logger.info("=" * 80 + "\n")
    
    # Load environment variables
    load_dotenv()
    
    uri = os.getenv('URI')
    username = os.getenv('USERNAME')
    password = os.getenv('PASSWORD')
    gemini_api_key = os.getenv('GOOGLE_API_KEY')
    
    if not all([uri, username, password]):
        logger.error("✗ Missing environment variables. Please set URI, USERNAME, and PASSWORD")
        logger.info("\nTo set environment variables:")
        logger.info("  export URI='your_neo4j_uri'")
        logger.info("  export USERNAME='your_username'")
        logger.info("  export PASSWORD='your_password'")
        return
    
    if not gemini_api_key:
        logger.warning("⚠ GOOGLE_API_KEY not found. Will use basic keyword extraction instead of AI.")
        logger.info("For better extraction, add to .env: GOOGLE_API_KEY='your_key'")
    
    # Initialize components
    graph_manager = None
    try:
        graph_manager = Neo4jGraphManager(uri, username, password)
        
        # Clear existing data to start fresh
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: CLEARING EXISTING GRAPH")
        logger.info("=" * 80)
        graph_manager.clear_graph()
        
        # Create constraints
        graph_manager.create_constraints()
        
        # Initialize other components with Gemini API key
        pdf_parser = PDFParser(gemini_api_key=gemini_api_key)
        data_ingestion = GraphDataIngestion(graph_manager)
        compliance_analysis = ComplianceAnalysis(graph_manager)
        
        # Prepare sample data
        regulation_data, policy_data, compliance_links = prepare_sample_data()
        
        # Parse PDFs for additional data
        try:
            parsed_obligations, parsed_clauses = enhance_with_parsed_pdf_data(pdf_parser)
            
            # Add parsed obligations to regulation data as a new section
            if parsed_obligations:
                logger.info(f"Adding {len(parsed_obligations)} parsed obligations to regulation graph")
                regulation_data['sections'].append({
                    'name': 'PDF Extracted Requirements',
                    'text': 'Requirements extracted from RBI Customer Service PDF',
                    'obligations': parsed_obligations[:10]  # Add first 10 parsed obligations
                })
            else:
                logger.info("No additional obligations extracted from reg.pdf")
            
            # Add parsed clauses to policy data
            if parsed_clauses:
                logger.info(f"Adding {len(parsed_clauses)} parsed clauses to policy graph")
                policy_data['clauses'].extend(parsed_clauses[:10])  # Add first 10 parsed clauses
            else:
                logger.info("No additional clauses extracted from policy.pdf")
                
        except Exception as e:
            logger.warning(f"Could not parse PDFs in detail: {e}")
            logger.info("Continuing with sample data only...")
        
        # Ingest regulation data
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: INGESTING DATA INTO GRAPH")
        logger.info("=" * 80)
        data_ingestion.create_regulation_graph(regulation_data)
        data_ingestion.create_policy_graph(policy_data)
        data_ingestion.create_compliance_links(compliance_links)
        
        # Analyze compliance gaps
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: COMPLIANCE ANALYSIS")
        logger.info("=" * 80)
        uncovered_obligations = compliance_analysis.find_uncovered_obligations()
        
        # Show graph statistics
        compliance_analysis.get_graph_statistics()
        
        logger.info("\n" + "=" * 80)
        logger.info("✓ GRAPH INGESTION COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"\n✓ Graph is live and accessible at: {uri.replace('+s', '')}")
        logger.info("\nQuick start queries:")
        logger.info("  MATCH (n) RETURN n LIMIT 50")
        logger.info("  MATCH p=(r:Regulation)-[*]-(o:Obligation) RETURN p")
        logger.info("  MATCH (c:Clause)-[:COVERS]->(o:Obligation) RETURN c, o")
        logger.info("\n✓ Connection kept open - graph remains accessible")
        
    except Exception as e:
        logger.error(f"✗ Error during execution: {e}")
        raise


if __name__ == "__main__":
    main()
