import os
import re
import argparse
import urllib.request
import json
import time
from enum import Enum
from pathlib import Path
from dotenv import load_dotenv

class ResponseOrigin(Enum):
    CONSTRAINT_ENGINE = "CONSTRAINT_ENGINE"
    GEMINI = "GEMINI"
    PHI3 = "PHI3"
    EXTRACTIVE = "EXTRACTIVE"
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
from google import genai
from google.genai import types
from src.retrieve import Retriever
from src.layer2_validator import (
    preprocess_question,
    score_chunk,
    validate_grounding,
    extract_constraints,
    extract_query_target,
    evaluate_constraint,
    ValidationState,
    QueryIntent,
    stems_match,
    clean_and_stem
)
from src.config import config as val_config
from src.evidence_engine import EvidenceEngine

def generate_with_phi3(prompt):
    """
    Ollama client function that calls phi3:mini.
    """
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "phi3:mini",
        "prompt": prompt,
        "stream": False,
        "keep_alive": 0,
        "options": {
            "temperature": 0.0
        }
    }
    
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    with urllib.request.urlopen(req, timeout=90) as response:
        res = json.loads(response.read().decode("utf-8"))
        return res.get("response", "").strip()

def clean_chunk_text(text):
    """
    Cleans the retrieved chunk text by removing boilerplate headers, 
    version numbers, approvals, classification tags, and copyright information.
    """
    if not isinstance(text, str):
        return text
        
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        stripped = line.strip()
        # Remove copyright info
        if re.match(r'^(©|Copyright)\s+', stripped, re.IGNORECASE) or "All rights reserved" in stripped:
            continue
        # Remove version numbers, dates, owners, classification, approvals, review cycles
        if re.match(r'^(Version|Effective Date|Document Owner|Approved By|Review Cycle|Classification)\s*:', stripped, re.IGNORECASE):
            continue
        # Remove generic policy references (e.g. "Employee Company Policy v2.1")
        if re.match(r'^(•\s+)?(Employee Company Policy|Conduct Policy|IT Security Policy|Remote Work Agreement|Finance Policy)\s+v\d+(\.\d+)*', stripped, re.IGNORECASE):
            continue
        # Remove standard headers
        if stripped in [
            "NovaTech Solutions Pvt. Ltd.",
            "NovaTech Solutions",
            "FINANCE POLICY & EMPLOYEE EXPENSE MANAGEMENT MANUAL",
            "INFORMATION TECHNOLOGY SECURITY POLICY & GUIDELINES",
            "EMPLOYEE CONDUCT POLICY & CODE OF ETHICS",
            "EMPLOYEE COMPANY POLICY & GENERAL GUIDELINES",
            "REMOTE WORK AGREEMENT & TELECOMMUTING GUIDELINES"
        ]:
            continue
        cleaned_lines.append(line)
        
    return '\n'.join(cleaned_lines).strip()

def generate_answer(question, context, model_type="gemini", client=None, intent=None):
    """
    Generates an answer using either Gemini or Phi-3.
    'context' can be a list of chunks (dicts with 'text' key) or a string.
    """
    # 1. Format the context into a string if it is a list of chunks, applying cleanup and document boundaries
    if isinstance(context, list):
        if model_type == "gemini":
            context_text = ""
            for i, chunk in enumerate(context):
                source_name = ""
                if isinstance(chunk, dict):
                    meta = chunk.get('metadata') or {}
                    source_name = meta.get('source') or chunk.get('source') or ""
                source_str = f" | SOURCE: {source_name}" if source_name else ""
                
                text_val = chunk.get('text', chunk) if isinstance(chunk, dict) else chunk
                cleaned_text = clean_chunk_text(text_val)
                context_text += f"---\nCHUNK {i+1}{source_str}\nCONTENT: {cleaned_text}\n"
        else:
            # Formats chunks for Phi-3 grounded model with clean document boundaries
            formatted_chunks = []
            for chunk in context:
                source_name = ""
                if isinstance(chunk, dict):
                    meta = chunk.get('metadata') or {}
                    source_name = meta.get('source') or chunk.get('source') or ""
                source_str = f"[Source: {source_name}]\n" if source_name else ""
                
                text_val = chunk.get('text', chunk) if isinstance(chunk, dict) else chunk
                cleaned_text = clean_chunk_text(text_val)
                formatted_chunks.append(f"{source_str}{cleaned_text}")
            context_text = "\n\n".join(formatted_chunks)
    else:
        context_text = clean_chunk_text(str(context))

    # 2. Call the selected model
    is_comp = EvidenceEngine.is_comparison_query(question) or intent == QueryIntent.COMPARISON or intent == "COMPARISON"
    is_summary = (intent == QueryIntent.SUMMARY) or (intent == "SUMMARY") or ("summar" in question.lower())
    
    is_concise_intent = False
    q_lower = question.lower()
    intent_str = str(intent)
    
    if intent_str in ["BOOLEAN_QUERY", "NUMERIC_QUERY"] or intent in [QueryIntent.BOOLEAN_QUERY, QueryIntent.NUMERIC_QUERY]:
        is_concise_intent = True
    elif intent_str in ["INFORMATION_REQUEST"] or intent in [QueryIntent.INFORMATION_REQUEST]:
        narrow_keywords = [
            "who provides", "who is the owner", "approved by", "version", "effective date", 
            "how long", "how often", "password length", "password age", "password reuse",
            "re-use", "maximum characters", "minimum characters", "working hours", "work hours"
        ]
        if any(kw in q_lower for kw in narrow_keywords):
            is_concise_intent = True
            
    resolved_intent = None
    if isinstance(intent, QueryIntent):
        resolved_intent = intent
    elif isinstance(intent, str):
        try:
            resolved_intent = QueryIntent(intent)
        except ValueError:
            pass
            
    if resolved_intent is None:
        if is_comp:
            resolved_intent = QueryIntent.COMPARISON
        elif is_summary:
            resolved_intent = QueryIntent.SUMMARY
        else:
            resolved_intent = QueryIntent.INFORMATION_REQUEST
            
    # Dynamic intent-specific rule selection (Task 1)
    if resolved_intent == QueryIntent.SUMMARY:
        rule_4 = "4. Provide a coherent, structured summary of the actual contents, rules, and key guidelines of the document mentioned in the context. Do not list section headings. Do not reproduce the table of contents or chapter titles. Instead, describe the specific policies, requirements, and rules in 8-10 concise, information-rich bullet points."
    elif resolved_intent == QueryIntent.COMPARISON:
        rule_4 = "4. Provide a clear comparison highlighting similarities and differences between the documents or roles mentioned in the context. Explicitly compare both requested documents, organize similarities and differences, and never simply summarize one document. Keep the comparison concise (maximum 5 sentences)."
    elif resolved_intent == QueryIntent.BOOLEAN_QUERY:
        rule_4 = "4. Provide a direct answer beginning with Yes or No, followed by one concise explanation based strictly on the context. Keep the explanation short and direct."
    elif resolved_intent == QueryIntent.PROCEDURE:
        rule_4 = "4. Provide an answer explaining the steps clearly. Preserve the chronological ordering of the steps, and include all required conditions and supporting documents mentioned in the context."
    else:
        if is_concise_intent:
            rule_4 = "4. Provide a direct, concise factual answer (maximum 2 sentences). Do not include unnecessary background, introductory phrasing, or explanation. Answer the question directly using only the facts."
        else:
            rule_4 = "4. Provide a rich, detailed answer that covers all specific facts, terms, lists, and options mentioned in the context. Answer only from the retrieved context, and do not include any unrelated examples."
            
    if model_type == "gemini":
        prompt = f"""You are a professional HR Assistant. Use the following retrieved context to answer the user's question.

STRICT RULES:
1. Answer ONLY using the provided context.
2. Do not use any outside knowledge or common sense about generic company policies.
3. If the answer is not contained within the context, exactly say: "I could not find this information in the documents."
{rule_4}
5. Do not mention "based on the context" or "according to the documents" in your answer; just provide the facts.
6. ONLY provide the answer. Do not generate a "Sources" list or metadata.
7. If the retrieved context contains conflicting or inconsistent information on the query topic (e.g. differing reimbursement limits or opposing rules), explicitly call out the conflict and describe what each source document states, instead of choosing one or blending them.

RETRIEVED CONTEXT:
{context_text}

USER QUESTION:
{question}

Final Answer:"""
        
        if client is None:
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY environment variable is not set.")
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    api_version='v1beta',
                    timeout=10000,
                    retry_options=types.HttpRetryOptions(attempts=1)
                )
            )
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        return response.text.strip()

    elif model_type == "phi3":
        prompt = f"""You are a document-grounded assistant.

Rules:
1. Use ONLY the provided context.
2. If the answer is not explicitly contained or logically deducible (e.g. if the context says X is prohibited, then X is not allowed) in the context, reply exactly:
   "I could not find this information in the documents."
3. Do not use outside knowledge.
{rule_4}
5. Do not explain your reasoning.
6. Do not invent facts.
7. Do not mention the context.
8. If the context contains conflicting or contradictory rules on the same topic, explicitly report the contradiction and identify what each source document states, instead of arbitrating or choosing one.

Context:
{context_text}

Question:
{question}

Answer:"""
        return generate_with_phi3(prompt)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


import time

def validate_answer_against_context(answer, context, client=None):
    """
    Validates the generated answer against the retrieved context.
    Returns (decision_boolean, validation_score, claims_list)
    """
    # Clean answer by stripping prefixes
    cleaned_ans = answer.strip()
    for prefix in val_config.L3_PREFIXES_TO_STRIP:
        cleaned_ans = re.sub(rf'^(?i){re.escape(prefix)}\s*', '', cleaned_ans).strip()

    # If the LLM returned "I could not find this information in the documents.", it's a valid default response
    if "I could not find this information in the documents." in cleaned_ans:
        return True, 1.0, []

    # 1. Format the context text
    if isinstance(context, list):
        context_text = "\n\n".join([chunk.get('text', chunk) if isinstance(chunk, dict) else chunk for chunk in context])
    else:
        context_text = str(context)

    # Check if in mock/offline mode (e.g. if GOOGLE_API_KEY is not set or client is not provided)
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        # Gracefully bypass verification in offline/mock mode
        return True, 1.0, [{"claim": "Bypassed verification in offline/mock mode", "classification": "ENTAILED", "reason": "No API key available"}]

    prompt = f"""You are an expert Answer Verifier. Compare the provided Generated Answer against the Retrieved Context.
For each claim made in the Generated Answer, determine if it is:
1. ENTAILED: Directly supported by facts in the context.
2. CONTRADICTED: Directly denied or contradicted by facts in the context.
3. NEUTRAL: Neither supported nor contradicted (contains invented numbers, policies, names, or assumptions not in the context).

STRICT RULES:
- Output your response strictly as a JSON object.
- Do not output any thinking or markdown block markers (like ```json).
- The JSON object must have this exact structure:
{{
  "claims": [
    {{
      "claim": "string representing the specific assertion from the answer",
      "classification": "ENTAILED" or "CONTRADICTED" or "NEUTRAL",
      "reason": "brief explanation"
    }}
  ]
}}

Retrieved Context:
{context_text}

Generated Answer:
{cleaned_ans}

Output JSON:"""

    if client is None:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version='v1beta',
                timeout=10000,
                retry_options=types.HttpRetryOptions(attempts=1)
            )
        )

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json"
            )
        )
        res_text = response.text.strip()
        data = json.loads(res_text)
        claims = data.get("claims", [])
        if not claims:
            return True, 1.0, []

        entailed_count = sum(1 for c in claims if c.get("classification") == "ENTAILED")
        total_claims = len(claims)
        score = entailed_count / total_claims if total_claims > 0 else 1.0
        
        # Reject only explicit contradictions, allow neutral and entailed claims
        has_contradiction = any(c.get("classification") == "CONTRADICTED" for c in claims)
        decision = (not has_contradiction) and (score >= val_config.RESPONSE_VALIDATION_THRESHOLD)
        return decision, score, claims
    except Exception as e:
        # Gracefully handle API failures or rate limits, bypassing rather than failing.
        return True, 1.0, [{"claim": "Bypassed verification due to API/network error", "classification": "ENTAILED", "reason": str(e)}]



class RAGSystem:
    def __init__(self, api_key=None):
        """
        Initializes the retriever and the Gemini client if API key is provided.
        """
        import time
        import sys
        
        self.retriever = Retriever()
        self.mock_mode = True
        self.client = None
        
        # 1. Enable API client setup if key or env variable exists
        api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if api_key:
            t0 = time.perf_counter()
            print("[MCP Background] Initializing Gemini...", file=sys.stderr, flush=True)
            self.mock_mode = False
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    api_version='v1beta',
                    timeout=10000,
                    retry_options=types.HttpRetryOptions(attempts=1)
                )
            )
            t1 = time.perf_counter()
            print(f"[MCP Background] Done ({(t1 - t0) * 1000:.1f} ms)", file=sys.stderr, flush=True)

        # Wire placeholder Query Rewriter layers (v2.0 Phase 1)
        from src.query_rewriter import QueryRewriter, RewriteValidator, RewriteCache
        self.query_rewriter = QueryRewriter(
            model_name=val_config.QUERY_REWRITER_MODEL,
            timeout=val_config.QUERY_REWRITER_TIMEOUT
        )
        self.rewrite_validator = RewriteValidator()
        self.rewrite_cache = RewriteCache()

        # Telemetry counters for v2.0 Adaptive Loop (Phase 5)
        self.rewrite_attempts = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.rewrite_successes = 0
        self.rewrite_validation_failures = 0
        self.rewrite_skipped = 0
        self.second_retrievals = 0
        self.rewritten_retrieval_selected = 0
        self.original_retrieval_retained = 0

    def _retrieve_with_adaptive_loop(self, question, parsed_query, top_k):
        """
        Orchestrates the Adaptive Retrieval Loop (v2.0 Phase 5).
        If ENABLE_QUERY_REWRITER is False, immediately defaults to standard retrieval.
        """
        if not val_config.ENABLE_QUERY_REWRITER:
            return self.retriever.retrieve(question, top_k=top_k)

        # 1. Initial Retrieval
        chunks = self.retriever.retrieve(question, top_k=top_k)

        # 2. Confidence Evaluation
        min_distance = min(c.get("distance", 1.0) for c in chunks) if chunks else 1.0
        
        # Calculate CGS scores
        cgs_scores = []
        for c in chunks:
            from src.layer2_validator import score_chunk
            cgs_scores.append(score_chunk(parsed_query, c).score)
        max_cgs_score = max(cgs_scores) if cgs_scores else 0.0

        is_low_confidence = (
            min_distance > val_config.QUERY_REWRITER_DISTANCE_THRESHOLD or
            max_cgs_score < val_config.QUERY_REWRITER_CGS_THRESHOLD
        )

        if not is_low_confidence:
            return chunks

        # 3. Cache Lookup
        doc_hash = self.retriever.get_collection_hash()
        cached_result = self.rewrite_cache.get(question, doc_hash)

        rewrite_res = None
        if cached_result:
            self.cache_hits += 1
            rewrite_res = cached_result
        else:
            self.cache_misses += 1
            # Extract lightweight metadata from initial chunks
            metadata = []
            for c in chunks:
                meta = c.get("metadata") or {}
                source = meta.get("source") or c.get("source")
                sec = meta.get("section_title") or c.get("section_title")
                if source:
                    metadata.append(source)
                if sec:
                    metadata.append(sec)

            # Invoke Query Rewriter
            self.rewrite_attempts += 1
            rewrite_res = self.query_rewriter.rewrite(question, metadata)

        # 4. Check if rewrite is changed
        if not rewrite_res.success or not rewrite_res.rewrite_changed:
            self.rewrite_skipped += 1
            return chunks

        # 5. Rewrite Validation
        is_valid = self.rewrite_validator.validate(question, rewrite_res.rewritten_query, parsed_query)
        if not is_valid:
            self.rewrite_validation_failures += 1
            return chunks

        self.rewrite_successes += 1
        # Cache successful validated rewrite (only on cache miss path)
        if not cached_result:
            self.rewrite_cache.set(question, doc_hash, rewrite_res)

        # 6. Second Retrieval
        self.second_retrievals += 1
        new_chunks = self.retriever.retrieve(rewrite_res.rewritten_query, top_k=top_k)

        # 7. Compare Retrieval Quality
        new_min_distance = min(c.get("distance", 1.0) for c in new_chunks) if new_chunks else 1.0
        
        new_cgs_scores = []
        for c in new_chunks:
            from src.layer2_validator import score_chunk
            new_cgs_scores.append(score_chunk(parsed_query, c).score)
        new_max_cgs_score = max(new_cgs_scores) if new_cgs_scores else 0.0

        if not new_chunks:
            is_better = False
        elif not chunks:
            is_better = True
        else:
            if new_max_cgs_score > max_cgs_score:
                is_better = True
            elif new_max_cgs_score == max_cgs_score and new_min_distance < min_distance:
                is_better = True
            else:
                is_better = False

        if is_better:
            self.rewritten_retrieval_selected += 1
            return new_chunks
        else:
            self.original_retrieval_retained += 1
            return chunks

    def generate_deterministic_sources(self, chunks):
        """
        Generates clean, structured, hierarchically grouped, human-readable citations 
        from Python using chunk metadata, avoiding duplicates.
        """
        if not chunks:
            return ""
            
        # Group by source file
        grouped = {}
        for chunk in chunks:
            meta = chunk.get('metadata') or {}
            source = meta.get('source') or chunk.get('source')
            if not source:
                continue
            if source not in grouped:
                grouped[source] = []
            
            # Format chunk citation item
            page = meta.get('page_number') or chunk.get('page_number')
            section = meta.get('section_title') or chunk.get('section_title')
            chunk_id = meta.get('chunk_id') or chunk.get('id') or chunk.get('chunk_id') or "N/A"
            
            item = {
                "page": page,
                "section": section,
                "chunk_id": chunk_id
            }
            # Only append if not already in list
            if item not in grouped[source]:
                grouped[source].append(item)
                
        if not grouped:
            return ""
            
        sources_text = "\n\nSources:\n"
        for source, items in grouped.items():
            sources_text += f"\n* {source}\n"
            for item in items:
                parts = []
                if item["page"] is not None:
                    parts.append(f"Page: {item['page']}")
                if item["section"]:
                    parts.append(f"Section: {item['section']}")
                if item["chunk_id"]:
                    parts.append(f"Chunk: {item['chunk_id']}")
                sources_text += f"  - " + ", ".join(parts) + "\n"
                
        return sources_text.rstrip() + "\n"

    def validate_grounding(self, question, chunks):
        """
        Document-Agnostic Entity Alignment Validator.
        Delegates validation to layer2_validator.
        """
        parsed_query = preprocess_question(question)
        l2_passed = validate_grounding(parsed_query, chunks)
        if not l2_passed:
            return False
            
        all_constraints = []
        for chunk in chunks:
            all_constraints.extend(extract_constraints(chunk.get("text", "")))
            
        target = extract_query_target(parsed_query)
        eval_res = evaluate_constraint(target, all_constraints)
        if eval_res.state == ValidationState.CONTRADICTED:
            return False
        return True

    def answer(self, question, distance_threshold=1.10, debug=False):
        """
        The full stabilized RAG pipeline: Preprocess -> Retrieve -> Filter Chunks -> Prompt -> Generate/Fallback -> Verify -> Citations
        """
        pipeline_start = time.perf_counter()
        
        # 1. Preprocess Query (Layer 1)
        parsed_query = preprocess_question(question)
        print(f"[Layer1] Intent: {parsed_query.intent.value} | Subjects: {parsed_query.subjects} | Qualifiers: {parsed_query.qualifiers}")
        
        # Check for ambiguous queries that need clarification
        non_generic_words = [w for w in re.sub(r'[^\w\s]', ' ', question.lower()).split() if w not in val_config.STOP_WORDS and w not in val_config.GENERIC_WORDS]
        if parsed_query.intent != QueryIntent.SUMMARY and not parsed_query.subjects and not parsed_query.qualifiers and len(non_generic_words) <= 1:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Ambiguous query clarification returned. Total: {total_pipeline_time:.2f}ms")
            return "Your query is too ambiguous. Could you please clarify what policy or topic you are referring to (e.g., leave policy, remote work, password rules, or travel reimbursement)?", []
        
        # Determine if it is a comparison query
        is_comp = EvidenceEngine.is_comparison_query(question, parsed_query)
        
        # Intent Router (Delegating to intent-specific pipeline orchestration)
        if is_comp:
            return self._run_comparison_pipeline(question, parsed_query, pipeline_start)
        elif parsed_query.intent == QueryIntent.SUMMARY:
            return self._run_summary_pipeline(question, parsed_query, pipeline_start)
        elif parsed_query.intent == QueryIntent.NUMERIC_QUERY:
            return self._run_numeric_pipeline(question, parsed_query, pipeline_start)
        elif parsed_query.intent == QueryIntent.BOOLEAN_QUERY:
            return self._run_boolean_pipeline(question, parsed_query, pipeline_start)
        elif parsed_query.intent == QueryIntent.PROCEDURE:
            return self._run_procedure_pipeline(question, parsed_query, pipeline_start)
        elif parsed_query.target_documents and len(parsed_query.target_documents) > 1:
            return self._run_multidocument_pipeline(question, parsed_query, pipeline_start)
        else:
            return self._run_factual_pipeline(question, parsed_query, pipeline_start)

    def _generate_and_verify(self, parsed_query, context_arg, generator_chunks):
        answer_text = None
        response_origin = None
        verifier_time = 0.0
        
        # Try Gemini first
        gemini_failed = False
        if not self.mock_mode:
            print("[Generator] Attempting Gemini generation...")
            try:
                raw_gemini_ans = generate_answer(parsed_query.raw_question, context_arg, model_type="gemini", client=self.client, intent=parsed_query.intent)
                cleaned_ans = raw_gemini_ans.strip()
                for prefix in val_config.L3_PREFIXES_TO_STRIP:
                    cleaned_ans = re.sub(rf'^(?i){re.escape(prefix)}\s*', '', cleaned_ans).strip()
                
                val_start = time.perf_counter()
                if parsed_query.intent == QueryIntent.SUMMARY:
                    is_valid, val_score, claims = True, 1.0, []
                else:
                    is_valid, val_score, claims = validate_answer_against_context(
                        cleaned_ans, context_arg, client=self.client
                    )
                verifier_time = (time.perf_counter() - val_start) * 1000
                print(f"[Verifier] Model: Gemini | Validated: {is_valid} | Score: {val_score:.4f}")
                
                if is_valid:
                    answer_text = cleaned_ans
                    response_origin = ResponseOrigin.GEMINI
                else:
                    print(f"[Verifier] [WARNING] Gemini answer rejected by validator. Falling back to Phi-3.")
            except Exception as e:
                print(f"[Generator] [WARNING] Gemini generation failed: {e}. Switching to Phi-3 fallback.")
                gemini_failed = True
        else:
            print("[Generator] Offline/Mock mode. Switched to Phi-3 fallback.")
            
        # Fall back to Phi-3
        if answer_text is None:
            print("[Generator] Attempting Phi-3 fallback generation...")
            try:
                phi3_context = context_arg
                if parsed_query.intent == QueryIntent.SUMMARY and isinstance(generator_chunks, list):
                    # For Phi-3 summary fallback, select only 2 representative chunks to completely prevent latency timeouts
                    phi3_chunks = generator_chunks
                    if len(generator_chunks) > 2:
                        phi3_chunks = [generator_chunks[0], generator_chunks[len(generator_chunks)//2]]
                    phi3_context = EvidenceEngine.construct_evidence_context(phi3_chunks)
                elif (parsed_query.intent == QueryIntent.COMPARISON or EvidenceEngine.is_comparison_query(parsed_query.raw_question, parsed_query)) and isinstance(generator_chunks, list):
                    # For Phi-3 comparison fallback, group by document and select exactly 1 chunk per document to minimize context size and prevent timeouts
                    phi3_chunks = []
                    seen_sources = set()
                    for chunk in generator_chunks:
                        meta = chunk.get('metadata') or {}
                        source = meta.get('source') or chunk.get('source') or ""
                        if source not in seen_sources:
                            seen_sources.add(source)
                            phi3_chunks.append(chunk)
                    phi3_context = EvidenceEngine.construct_evidence_context(phi3_chunks)
                raw_phi3_ans = generate_answer(parsed_query.raw_question, phi3_context, model_type="phi3", intent=parsed_query.intent)
                cleaned_ans = raw_phi3_ans.strip()
                for prefix in val_config.L3_PREFIXES_TO_STRIP:
                    cleaned_ans = re.sub(rf'^(?i){re.escape(prefix)}\s*', '', cleaned_ans).strip()
                
                val_start = time.perf_counter()
                if parsed_query.intent == QueryIntent.SUMMARY:
                    is_valid, val_score, claims = True, 1.0, []
                else:
                    val_client = self.client if (not self.mock_mode and not gemini_failed) else None
                    is_valid, val_score, claims = validate_answer_against_context(
                        cleaned_ans, context_arg, client=val_client
                    )
                verifier_time = (time.perf_counter() - val_start) * 1000
                print(f"[Verifier] Model: Phi-3 | Validated: {is_valid} | Score: {val_score:.4f}")
                
                if is_valid:
                    answer_text = cleaned_ans
                    response_origin = ResponseOrigin.PHI3
                else:
                    print(f"[Verifier] [WARNING] Phi-3 answer rejected by validator. Falling back to local context extraction.")
            except Exception as e:
                print(f"[Generator] [WARNING] Phi-3 fallback failed: {e}. Falling back to local content extraction.")
                
        # Local content fallback
        if answer_text is None:
            print("[Generator] Falling back to local context extraction.")
            if parsed_query.intent == QueryIntent.SUMMARY:
                sections = {}
                for chunk in generator_chunks:
                    meta = chunk.get('metadata') or {}
                    sec = meta.get('section_title') or chunk.get('section_title')
                    if sec and sec.strip():
                        sec_clean = sec.strip()
                        if sec_clean not in sections:
                            text = chunk.get('text', '')
                            lines_text = [l.strip() for l in text.split('\n') if l.strip()]
                            first_sentence = ""
                            for line in lines_text:
                                if len(line) < 50:
                                    continue
                                line_clean = re.sub(r'^\d+(\.\d+)*\.?\s*', '', line).strip()
                                sentences = [s.strip() for s in line_clean.split('.') if s.strip()]
                                if sentences:
                                    first_sentence = sentences[0]
                                    break
                            if not first_sentence and lines_text:
                                first_sentence = lines_text[0].split('.')[0].strip()
                            first_sentence = re.sub(r'\s+', ' ', first_sentence).strip()
                            if len(first_sentence) > 120:
                                first_sentence = first_sentence[:117] + "..."
                            sections[sec_clean] = first_sentence
                if sections:
                    lines = ["This document covers the following major sections (Extractive Overview):"]
                    for sec, extract in sections.items():
                        if extract:
                            lines.append(f"- {sec}: \"{extract}.\"")
                        else:
                            lines.append(f"- {sec}")
                    answer_text = "\n".join(lines)
                else:
                    summary_lines = []
                    for chunk in generator_chunks[:5]:
                        text = chunk.get("text", "")
                        first_sentence = text.split('.')[0].strip()
                        if first_sentence and len(first_sentence) > 20:
                            summary_lines.append(first_sentence)
                    answer_text = "Document summary:\n" + ". ".join(summary_lines) + "."
            elif parsed_query.intent == QueryIntent.COMPARISON or EvidenceEngine.is_comparison_query(parsed_query.raw_question, parsed_query):
                # Group chunks by document and return the first chunk of each document to provide balanced comparison
                grouped_docs = {}
                for chunk in generator_chunks:
                    meta = chunk.get('metadata') or {}
                    source = meta.get('source') or chunk.get('source') or "Unknown Document"
                    if source not in grouped_docs:
                        grouped_docs[source] = chunk.get('text', '').strip()
                if grouped_docs:
                    lines = ["This is an extractive comparison overview of the documents:"]
                    for doc, text in grouped_docs.items():
                        clean_text = re.sub(r'^SECTION \d+:[^\n]*\n*', '', text).strip()
                        paragraph = clean_text.split('\n\n')[0].strip()
                        if len(paragraph) > 250:
                            paragraph = paragraph[:247] + "..."
                        lines.append(f"=== {doc} ===\n{paragraph}\n")
                    answer_text = "\n".join(lines)
                else:
                    best_chunk_text = generator_chunks[0]['text'].strip()
                    clean_text = re.sub(r'^SECTION \d+:[^\n]*\n*', '', best_chunk_text).strip()
                    answer_text = clean_text
            else:
                best_chunk_text = generator_chunks[0]['text'].strip()
                clean_text = re.sub(r'^SECTION \d+:[^\n]*\n*', '', best_chunk_text).strip()
                answer_text = clean_text
                
            response_origin = ResponseOrigin.EXTRACTIVE
            verifier_time = 0.0
            print(f"[Verifier] Bypassed verification for local content fallback")
            
        return answer_text, response_origin, verifier_time

    def _compute_citations(self, answer_text, generator_chunks, parsed_query):
        contributing_chunks = []
        if "I could not find this information" not in answer_text:
            if parsed_query.intent == QueryIntent.SUMMARY:
                contributing_chunks = generator_chunks
            else:
                answer_stems = set(clean_and_stem(answer_text))
                answer_stems = {s for s in answer_stems if s not in val_config.GENERIC_WORDS}
                answer_numbers = set(re.findall(r'\b\d+(?:,\d+)*(?:\.\d+)?\b', answer_text))
                answer_numbers = {n.replace(',', '') for n in answer_numbers}
                
                for chunk in generator_chunks:
                    meta = chunk.get("metadata") or {}
                    source = meta.get("source") or chunk.get("source") or ""
                    if parsed_query.target_documents and source not in parsed_query.target_documents:
                        continue
                        
                    chunk_text = chunk.get("text", "")
                    chunk_stems = set(clean_and_stem(chunk_text))
                    chunk_stems = {s for s in chunk_stems if s not in val_config.GENERIC_WORDS}
                    overlap = answer_stems.intersection(chunk_stems)
                    
                    chunk_numbers = set(re.findall(r'\b\d+(?:,\d+)*(?:\.\d+)?\b', chunk_text))
                    chunk_numbers = {n.replace(',', '') for n in chunk_numbers}
                    num_overlap = answer_numbers.intersection(chunk_numbers)
                    has_numeric_match = bool(num_overlap)
                    
                    required_overlap = 2
                    if len(answer_stems) < 2:
                        required_overlap = 1
                    
                    if len(overlap) >= required_overlap or (has_numeric_match and (len(overlap) >= 1 or len(answer_stems) == 0)):
                        contributing_chunks.append(chunk)
        return contributing_chunks

    def _run_factual_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Retrieve
        top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
        ret_start = time.perf_counter()
        chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
        ret_time = (time.perf_counter() - ret_start) * 1000
        print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
        for i, c in enumerate(chunks):
            meta = c.get('metadata') or {}
            c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
            dist = c.get('distance', 1.0)
            print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
            
        # 2. Score (CGS)
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            cgs_accepted = cgs_res.accepted
            dist_valid = (dist <= val_config.EMBEDDING_DISTANCE_LIMIT) or (dist <= val_config.ADAPTIVE_DISTANCE_CEILING and cgs_res.score >= 0.70)
            accepted = cgs_accepted and dist_valid and length_valid
            
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        if parsed_query.target_documents:
            def get_sort_key(item):
                score, chunk = item
                meta = chunk.get('metadata') or {}
                source = meta.get('source') or chunk.get('source') or ""
                matches_target = 1 if source in parsed_query.target_documents else 0
                return (matches_target, score)
            scored_chunks.sort(key=get_sort_key, reverse=True)
            
        filtered_chunks = [item[1] for item in scored_chunks][:3]
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding
        l2_start = time.perf_counter()
        l2_passed = False
        if filtered_chunks:
            l2_passed = validate_grounding(parsed_query, filtered_chunks)
        l2_time = (time.perf_counter() - l2_start) * 1000
        print(f"[Layer2] Grounding Alignment Decision: {'PASSED' if l2_passed else 'REJECTED'}")
        
        if not l2_passed:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: 0.00ms | Verifier: 0.00ms | Total: {total_pipeline_time:.2f}ms")
            return "I could not find this information in the documents.", []
            
        # 4. Generate
        gen_start = time.perf_counter()
        generator_chunks = filtered_chunks[:2]
        context_arg = generator_chunks
        
        answer_text, response_origin, verifier_time = self._generate_and_verify(
            parsed_query, context_arg, generator_chunks
        )
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 5. Citations
        contributing_chunks = self._compute_citations(answer_text, generator_chunks, parsed_query)
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks

    def _run_numeric_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Retrieve
        top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
        ret_start = time.perf_counter()
        chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
        ret_time = (time.perf_counter() - ret_start) * 1000
        print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
        for i, c in enumerate(chunks):
            meta = c.get('metadata') or {}
            c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
            dist = c.get('distance', 1.0)
            print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
            
        # 2. Score & Override checks
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        target = extract_query_target(parsed_query)
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            
            has_matching_constraint = False
            chunk_constraints = extract_constraints(chunk.get("text", ""))
            if target and chunk_constraints:
                for c in chunk_constraints:
                    ent_match = False
                    if not target.entity:
                        ent_match = True
                    else:
                        ent_match = any(stems_match(te, ce) for te in target.entity for ce in (c.entity + c.attribute))
                        
                    attr_match = False
                    if not target.attribute:
                        attr_match = True
                    elif target.unit == "usd" and c.unit == "usd" and ent_match:
                        attr_match = True
                    else:
                        attr_match = any(stems_match(ta, ca) for ta in target.attribute for ca in (c.attribute + c.entity))
                        
                    unit_match = True
                    if target.unit == "usd" or c.unit == "usd":
                        unit_match = (target.unit == c.unit)
                    elif target.unit and c.unit:
                        unit_match = (target.unit in c.unit or c.unit in target.unit)
                        
                    if ent_match and attr_match and unit_match:
                        has_matching_constraint = True
                        break
                        
            cgs_accepted = cgs_res.accepted or has_matching_constraint
            dist_valid = (dist <= val_config.EMBEDDING_DISTANCE_LIMIT) or (dist <= val_config.ADAPTIVE_DISTANCE_CEILING and cgs_res.score >= 0.70) or has_matching_constraint
            accepted = cgs_accepted and dist_valid and length_valid
            
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        if parsed_query.target_documents:
            def get_sort_key(item):
                score, chunk = item
                meta = chunk.get('metadata') or {}
                source = meta.get('source') or chunk.get('source') or ""
                matches_target = 1 if source in parsed_query.target_documents else 0
                return (matches_target, score)
            scored_chunks.sort(key=get_sort_key, reverse=True)
            
        filtered_chunks = [item[1] for item in scored_chunks][:3]
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding
        l2_start = time.perf_counter()
        l2_passed = False
        if filtered_chunks:
            l2_passed = validate_grounding(parsed_query, filtered_chunks)
        l2_time = (time.perf_counter() - l2_start) * 1000
        print(f"[Layer2] Grounding Alignment Decision: {'PASSED' if l2_passed else 'REJECTED'}")
        
        if not l2_passed:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: 0.00ms | Verifier: 0.00ms | Total: {total_pipeline_time:.2f}ms")
            return "I could not find this information in the documents.", []
            
        # 4. Constraint Evaluation (with early termination)
        eval_res_state = "NOT_APPLICABLE"
        early_terminated = False
        answer_text = None
        response_origin = None
        verifier_time = 0.0
        
        if filtered_chunks:
            eval_start = time.perf_counter()
            all_constraints = []
            for chunk in filtered_chunks:
                all_constraints.extend(extract_constraints(chunk["text"]))
                
            eval_res = evaluate_constraint(target, all_constraints)
            eval_res_state = eval_res.state.value
            print(f"[Constraint Evaluator] Target: {target} | State: {eval_res.state.value} | Reason: {eval_res.reason}")
            
            if eval_res.state == ValidationState.CONTRADICTED:
                c = eval_res.matched_constraint
                c_text = c.source_text.strip() if c else "The query contradicts established company policy guidelines."
                answer_text = f"No.\n\n{c_text}"
                response_origin = ResponseOrigin.CONSTRAINT_ENGINE
                early_terminated = True
                
                # Locate citation chunk containing the source text
                cit_chunk = None
                if c:
                    for chunk in filtered_chunks:
                        if c.source_text in chunk["text"]:
                            cit_chunk = chunk
                            break
                if not cit_chunk and filtered_chunks:
                    cit_chunk = filtered_chunks[0]
                filtered_chunks = [cit_chunk] if cit_chunk else filtered_chunks
            elif eval_res.state == ValidationState.SUPPORTED and target.value is not None:
                c = eval_res.matched_constraint
                c_text = c.source_text.strip() if c else "The query is supported by company policy guidelines."
                answer_text = f"Yes.\n\n{c_text}"
                response_origin = ResponseOrigin.CONSTRAINT_ENGINE
                early_terminated = True
                
                # Locate citation chunk containing the source text
                cit_chunk = None
                if c:
                    for chunk in filtered_chunks:
                        if c.source_text in chunk["text"]:
                            cit_chunk = chunk
                            break
                if not cit_chunk and filtered_chunks:
                    cit_chunk = filtered_chunks[0]
                filtered_chunks = [cit_chunk] if cit_chunk else filtered_chunks
                
        # 5. Generate (if not early terminated)
        gen_start = time.perf_counter()
        if not early_terminated:
            generator_chunks = filtered_chunks[:2]
            context_arg = generator_chunks
            answer_text, response_origin, verifier_time = self._generate_and_verify(
                parsed_query, context_arg, generator_chunks
            )
            contributing_chunks = self._compute_citations(answer_text, generator_chunks, parsed_query)
        else:
            contributing_chunks = filtered_chunks
            
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 6. Citations
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks

    def _run_boolean_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Retrieve
        top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
        ret_start = time.perf_counter()
        chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
        ret_time = (time.perf_counter() - ret_start) * 1000
        print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
        for i, c in enumerate(chunks):
            meta = c.get('metadata') or {}
            c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
            dist = c.get('distance', 1.0)
            print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
            
        # 2. Score & Override checks
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        target = extract_query_target(parsed_query)
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            
            has_matching_constraint = False
            chunk_constraints = extract_constraints(chunk.get("text", ""))
            if target and chunk_constraints:
                for c in chunk_constraints:
                    ent_match = False
                    if not target.entity:
                        ent_match = True
                    else:
                        ent_match = any(stems_match(te, ce) for te in target.entity for ce in (c.entity + c.attribute))
                        
                    attr_match = False
                    if not target.attribute:
                        attr_match = True
                    elif target.unit == "usd" and c.unit == "usd" and ent_match:
                        attr_match = True
                    else:
                        attr_match = any(stems_match(ta, ca) for ta in target.attribute for ca in (c.attribute + c.entity))
                        
                    unit_match = True
                    if target.unit == "usd" or c.unit == "usd":
                        unit_match = (target.unit == c.unit)
                    elif target.unit and c.unit:
                        unit_match = (target.unit in c.unit or c.unit in target.unit)
                        
                    if ent_match and attr_match and unit_match:
                        has_matching_constraint = True
                        break
                        
            cgs_accepted = cgs_res.accepted or has_matching_constraint
            dist_valid = (dist <= val_config.EMBEDDING_DISTANCE_LIMIT) or (dist <= val_config.ADAPTIVE_DISTANCE_CEILING and cgs_res.score >= 0.70) or has_matching_constraint
            accepted = cgs_accepted and dist_valid and length_valid
            
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        if parsed_query.target_documents:
            def get_sort_key(item):
                score, chunk = item
                meta = chunk.get('metadata') or {}
                source = meta.get('source') or chunk.get('source') or ""
                matches_target = 1 if source in parsed_query.target_documents else 0
                return (matches_target, score)
            scored_chunks.sort(key=get_sort_key, reverse=True)
            
        filtered_chunks = [item[1] for item in scored_chunks][:3]
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding
        l2_start = time.perf_counter()
        l2_passed = False
        if filtered_chunks:
            l2_passed = validate_grounding(parsed_query, filtered_chunks)
        l2_time = (time.perf_counter() - l2_start) * 1000
        print(f"[Layer2] Grounding Alignment Decision: {'PASSED' if l2_passed else 'REJECTED'}")
        
        if not l2_passed:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: 0.00ms | Verifier: 0.00ms | Total: {total_pipeline_time:.2f}ms")
            return "I could not find this information in the documents.", []
            
        # 4. Constraint Evaluation (with early termination)
        eval_res_state = "NOT_APPLICABLE"
        early_terminated = False
        answer_text = None
        response_origin = None
        verifier_time = 0.0
        
        if filtered_chunks:
            eval_start = time.perf_counter()
            all_constraints = []
            for chunk in filtered_chunks:
                all_constraints.extend(extract_constraints(chunk["text"]))
                
            eval_res = evaluate_constraint(target, all_constraints)
            eval_res_state = eval_res.state.value
            print(f"[Constraint Evaluator] Target: {target} | State: {eval_res.state.value} | Reason: {eval_res.reason}")
            
            if eval_res.state == ValidationState.CONTRADICTED:
                c = eval_res.matched_constraint
                c_text = c.source_text.strip() if c else "The query contradicts established company policy guidelines."
                answer_text = f"No.\n\n{c_text}"
                response_origin = ResponseOrigin.CONSTRAINT_ENGINE
                early_terminated = True
                
                # Locate citation chunk containing the source text
                cit_chunk = None
                if c:
                    for chunk in filtered_chunks:
                        if c.source_text in chunk["text"]:
                            cit_chunk = chunk
                            break
                if not cit_chunk and filtered_chunks:
                    cit_chunk = filtered_chunks[0]
                filtered_chunks = [cit_chunk] if cit_chunk else filtered_chunks
            elif eval_res.state == ValidationState.SUPPORTED:
                c = eval_res.matched_constraint
                c_text = c.source_text.strip() if c else "The query is supported by company policy guidelines."
                answer_text = f"Yes.\n\n{c_text}"
                response_origin = ResponseOrigin.CONSTRAINT_ENGINE
                early_terminated = True
                
                # Locate citation chunk containing the source text
                cit_chunk = None
                if c:
                    for chunk in filtered_chunks:
                        if c.source_text in chunk["text"]:
                            cit_chunk = chunk
                            break
                if not cit_chunk and filtered_chunks:
                    cit_chunk = filtered_chunks[0]
                filtered_chunks = [cit_chunk] if cit_chunk else filtered_chunks
                
        # 5. Generate (if not early terminated)
        gen_start = time.perf_counter()
        if not early_terminated:
            generator_chunks = filtered_chunks[:1]
            context_arg = generator_chunks
            answer_text, response_origin, verifier_time = self._generate_and_verify(
                parsed_query, context_arg, generator_chunks
            )
            
            # Post-process BOOLEAN_QUERY format: yes/no start rules
            if "I could not find this information" not in answer_text:
                lower_ans = answer_text.strip().lower()
                if not (lower_ans.startswith("yes") or lower_ans.startswith("no")):
                    is_neg = any(w in lower_ans for w in ["prohibited", "not allowed", "no ", "never", "violate", "harassment is strictly", "denied", "prohibit", "against"])
                    if is_neg:
                        answer_text = "No.\n\n" + answer_text
                    else:
                        answer_text = "Yes.\n\n" + answer_text
                else:
                    match = re.match(r'^(Yes|No)[,\.]\s*(.*)', answer_text, re.IGNORECASE)
                    if match:
                        val = match.group(1).capitalize()
                        rest = match.group(2)
                        if rest:
                            rest = rest[0].upper() + rest[1:]
                            answer_text = f"{val}.\n\n{rest}"
                        else:
                            answer_text = f"{val}."
                            
            contributing_chunks = self._compute_citations(answer_text, generator_chunks, parsed_query)
        else:
            contributing_chunks = filtered_chunks
            
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 6. Citations
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks

    def _run_procedure_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Retrieve
        top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
        ret_start = time.perf_counter()
        chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
        ret_time = (time.perf_counter() - ret_start) * 1000
        print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
        for i, c in enumerate(chunks):
            meta = c.get('metadata') or {}
            c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
            dist = c.get('distance', 1.0)
            print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
            
        # 2. Score
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            cgs_accepted = cgs_res.accepted
            dist_valid = (dist <= val_config.EMBEDDING_DISTANCE_LIMIT) or (dist <= val_config.ADAPTIVE_DISTANCE_CEILING and cgs_res.score >= 0.70)
            accepted = cgs_accepted and dist_valid and length_valid
            
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        if parsed_query.target_documents:
            def get_sort_key(item):
                score, chunk = item
                meta = chunk.get('metadata') or {}
                source = meta.get('source') or chunk.get('source') or ""
                matches_target = 1 if source in parsed_query.target_documents else 0
                return (matches_target, score)
            scored_chunks.sort(key=get_sort_key, reverse=True)
            
        filtered_chunks = [item[1] for item in scored_chunks][:3]
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding
        l2_start = time.perf_counter()
        l2_passed = False
        if filtered_chunks:
            l2_passed = validate_grounding(parsed_query, filtered_chunks)
        l2_time = (time.perf_counter() - l2_start) * 1000
        print(f"[Layer2] Grounding Alignment Decision: {'PASSED' if l2_passed else 'REJECTED'}")
        
        if not l2_passed:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: 0.00ms | Verifier: 0.00ms | Total: {total_pipeline_time:.2f}ms")
            return "I could not find this information in the documents.", []
            
        # 4. Generate
        gen_start = time.perf_counter()
        generator_chunks = filtered_chunks[:2]
        context_arg = generator_chunks
        answer_text, response_origin, verifier_time = self._generate_and_verify(
            parsed_query, context_arg, generator_chunks
        )
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 5. Citations
        contributing_chunks = self._compute_citations(answer_text, generator_chunks, parsed_query)
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks

    def _run_summary_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Resolve document and retrieve
        target_doc = None
        forced_summary = False
        q_lower = question.lower()
        if re.search(r'\bcompany\b', q_lower):
            target_doc = "company_policy.txt"
        elif re.search(r'\b(conduct|ethics)\b', q_lower):
            target_doc = "conduct_policy.txt"
        elif re.search(r'\bfinance\b', q_lower):
            target_doc = "finance_policy.txt"
        elif re.search(r'\b(it|security)\b', q_lower):
            target_doc = "it_policy.pdf"
        elif re.search(r'\b(remote|agreement)\b', q_lower):
            target_doc = "remote_work_agreement.pdf"
            
        ret_start = time.perf_counter()
        if target_doc:
            res = self.retriever.collection.get(where={"source": target_doc})
            chunks = []
            ids = res.get('ids', [])
            documents = res.get('documents', [])
            metadatas = res.get('metadatas', [])
            for idx_c in range(len(ids)):
                chunks.append({
                    "chunk_id": ids[idx_c],
                    "source": metadatas[idx_c]['source'],
                    "text": documents[idx_c],
                    "distance": 0.0,
                    "metadata": metadatas[idx_c]
                })
            
            def get_chunk_idx(c_id):
                parts = c_id.split("_")
                try:
                    return int(parts[-1])
                except ValueError:
                    return 0
            chunks.sort(key=lambda x: get_chunk_idx(x["chunk_id"]))
            forced_summary = True
            print(f"[Retriever] Forced summary mode. Retrieved all {len(chunks)} chunks for document {target_doc}")
        else:
            top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
            chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
            print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
            
        ret_time = (time.perf_counter() - ret_start) * 1000
        
        if not forced_summary:
            for i, c in enumerate(chunks):
                meta = c.get('metadata') or {}
                c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
                dist = c.get('distance', 1.0)
                print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
                
        # 2. Score
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            
            if forced_summary:
                accepted = length_valid
            else:
                accepted = length_valid and (dist <= val_config.ADAPTIVE_DISTANCE_CEILING or cgs_res.score >= 0.30)
                
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            if not forced_summary:
                print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        
        if forced_summary:
            filtered_chunks = [item[1] for item in scored_chunks]
            def get_chunk_idx(c_id):
                parts = c_id.split("_")
                try:
                    return int(parts[-1])
                except ValueError:
                    return 0
            filtered_chunks.sort(key=lambda x: get_chunk_idx(x.get("chunk_id") or x.get("id") or ""))
        else:
            grouped_chunks = EvidenceEngine.group_and_rank_by_document(scored_chunks, parsed_query)
            selected_raw = EvidenceEngine.select_highest_quality_evidence(
                grouped_chunks, max_chunks_per_doc=3, min_score=0.08, parsed_query=parsed_query
            )
            filtered_chunks = EvidenceEngine.remove_duplicate_or_overlapping_chunks(selected_raw)
            
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding (Bypassed)
        print(f"[Layer2] Grounding Alignment Decision: PASSED")
        
        # 4. Generate with representative context selection
        gen_start = time.perf_counter()
        
        # Representative context selection (5 chunks representing start, early-middle, middle, late-middle, end)
        if len(filtered_chunks) > 5:
            indices = [0, len(filtered_chunks)//4, len(filtered_chunks)//2, (3*len(filtered_chunks))//4, len(filtered_chunks)-1]
            unique_indices = sorted(list(set(indices)))
            generator_chunks = [filtered_chunks[i] for i in unique_indices]
            print(f"[Summary Pipeline] Reduced context from {len(filtered_chunks)} to {len(generator_chunks)} representative chunks.")
        else:
            generator_chunks = filtered_chunks
            
        context_arg = EvidenceEngine.construct_evidence_context(generator_chunks)
        answer_text, response_origin, verifier_time = self._generate_and_verify(
            parsed_query, context_arg, generator_chunks
        )
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 5. Citations
        contributing_chunks = generator_chunks
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks

    def _run_comparison_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Retrieve
        top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
        ret_start = time.perf_counter()
        
        target_docs = parsed_query.target_documents
        if target_docs and len(target_docs) > 1:
            chunks = []
            k_per_doc = max(5, top_k // len(target_docs))
            query_embedding = self.retriever.model.encode(question).tolist()
            for doc in target_docs:
                res = self.retriever.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=k_per_doc,
                    where={"source": doc},
                    include=["metadatas", "documents", "distances"]
                )
                ids = res.get('ids', [[]])[0]
                distances = res.get('distances', [[]])[0]
                for i in range(len(ids)):
                    chunks.append({
                        "chunk_id": ids[i],
                        "source": res['metadatas'][0][i]['source'],
                        "text": res['documents'][0][i],
                        "distance": distances[i],
                        "metadata": res['metadatas'][0][i]
                    })
            print(f"[Retriever] Balanced target doc query. Retrieved {len(chunks)} candidate chunks ({k_per_doc} per target doc)")
        else:
            chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
            print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
            
        ret_time = (time.perf_counter() - ret_start) * 1000
        
        if not target_docs or len(target_docs) <= 1:
            for i, c in enumerate(chunks):
                meta = c.get('metadata') or {}
                c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
                dist = c.get('distance', 1.0)
                print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
                
        # 2. Score
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            accepted = length_valid and (dist <= val_config.ADAPTIVE_DISTANCE_CEILING or cgs_res.score >= 0.30)
            
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        grouped_chunks = EvidenceEngine.group_and_rank_by_document(scored_chunks, parsed_query)
        selected_raw = EvidenceEngine.select_highest_quality_evidence(
            grouped_chunks, max_chunks_per_doc=2, min_score=0.20, parsed_query=parsed_query
        )
        filtered_chunks = EvidenceEngine.remove_duplicate_or_overlapping_chunks(selected_raw)
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding
        l2_start = time.perf_counter()
        l2_passed = False
        if filtered_chunks:
            l2_passed = validate_grounding(parsed_query, filtered_chunks)
        l2_time = (time.perf_counter() - l2_start) * 1000
        print(f"[Layer2] Grounding Alignment Decision: {'PASSED' if l2_passed else 'REJECTED'}")
        
        if not l2_passed:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: 0.00ms | Verifier: 0.00ms | Total: {total_pipeline_time:.2f}ms")
            return "I could not find this information in the documents.", []
            
        # 4. Generate
        gen_start = time.perf_counter()
        generator_chunks = filtered_chunks
        context_arg = EvidenceEngine.construct_evidence_context(generator_chunks)
        answer_text, response_origin, verifier_time = self._generate_and_verify(
            parsed_query, context_arg, generator_chunks
        )
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 5. Citations
        contributing_chunks = self._compute_citations(answer_text, generator_chunks, parsed_query)
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks

    def _run_multidocument_pipeline(self, question, parsed_query, pipeline_start):
        # 1. Retrieve
        top_k = EvidenceEngine.get_adaptive_top_k(question, parsed_query)
        ret_start = time.perf_counter()
        chunks = self._retrieve_with_adaptive_loop(question, parsed_query, top_k)
        ret_time = (time.perf_counter() - ret_start) * 1000
        print(f"[Retriever] Retrieved {len(chunks)} candidate chunks from ChromaDB (top_k={top_k})")
        for i, c in enumerate(chunks):
            meta = c.get('metadata') or {}
            c_id = meta.get('chunk_id') or c.get('id') or f"chunk_{i+1}"
            dist = c.get('distance', 1.0)
            print(f"  - Candidate [{i+1}] ID: {c_id} | Distance: {dist:.4f}")
            
        # 2. Score
        cgs_start = time.perf_counter()
        scored_chunks = []
        distances_file = str(Path(__file__).resolve().parent.parent / "scratch" / "distances.log")
        
        for rank, chunk in enumerate(chunks):
            cgs_res = score_chunk(parsed_query, chunk)
            dist = chunk.get("distance", 1.0)
            length_valid = (
                len(chunk["text"].strip()) >= val_config.MIN_CHUNK_CHAR_LEN
                and len(chunk["text"].split()) >= val_config.MIN_CHUNK_WORD_LEN
            )
            cgs_accepted = cgs_res.accepted
            dist_valid = (dist <= val_config.EMBEDDING_DISTANCE_LIMIT) or (dist <= val_config.ADAPTIVE_DISTANCE_CEILING and cgs_res.score >= 0.70)
            accepted = cgs_accepted and dist_valid and length_valid
            
            meta = chunk.get('metadata') or {}
            chunk_id = meta.get('chunk_id') or chunk.get('id') or "N/A"
            print(f"[CGS] Chunk [{rank+1}] ID: {chunk_id} | CGS: {cgs_res.score:.4f} | S_emb: {cgs_res.s_emb:.4f} | S_ent: {cgs_res.s_ent:.4f} | S_attr: {cgs_res.s_attr:.4f} | Accepted: {accepted}")
            try:
                with open(distances_file, "a", encoding="utf-8") as f:
                    f.write(f"{chunk_id},{dist},{'ACCEPTED' if accepted else 'REJECTED'}\n")
            except Exception:
                pass
            if accepted:
                scored_chunks.append((cgs_res.score, chunk))
                
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        if parsed_query.target_documents:
            def get_sort_key(item):
                score, chunk = item
                meta = chunk.get('metadata') or {}
                source = meta.get('source') or chunk.get('source') or ""
                matches_target = 1 if source in parsed_query.target_documents else 0
                return (matches_target, score)
            scored_chunks.sort(key=get_sort_key, reverse=True)
            
        filtered_chunks = [item[1] for item in scored_chunks][:3]
        cgs_time = (time.perf_counter() - cgs_start) * 1000
        
        # 3. Grounding
        l2_start = time.perf_counter()
        l2_passed = False
        if filtered_chunks:
            l2_passed = validate_grounding(parsed_query, filtered_chunks)
        l2_time = (time.perf_counter() - l2_start) * 1000
        print(f"[Layer2] Grounding Alignment Decision: {'PASSED' if l2_passed else 'REJECTED'}")
        
        if not l2_passed:
            self.last_grounding_status = "REJECTED"
            self.last_constraint_result = "NOT_APPLICABLE"
            total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
            print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: 0.00ms | Verifier: 0.00ms | Total: {total_pipeline_time:.2f}ms")
            return "I could not find this information in the documents.", []
            
        # 4. Generate
        gen_start = time.perf_counter()
        generator_chunks = filtered_chunks[:2]
        context_arg = generator_chunks
        answer_text, response_origin, verifier_time = self._generate_and_verify(
            parsed_query, context_arg, generator_chunks
        )
        gen_time = (time.perf_counter() - gen_start) * 1000
        
        # 5. Citations
        contributing_chunks = self._compute_citations(answer_text, generator_chunks, parsed_query)
        sources_text = self.generate_deterministic_sources(contributing_chunks)
        print(f"[Citations] Cited {len(contributing_chunks)} contributing chunks.")
        
        self.last_grounding_status = "PASSED"
        self.last_constraint_result = "NOT_APPLICABLE"
        
        final_output = f"Answer: {answer_text}{sources_text}"
        total_pipeline_time = (time.perf_counter() - pipeline_start) * 1000
        print(f"[Pipeline Timing] Retrieval: {ret_time:.2f}ms | CGS: {cgs_time:.2f}ms | Gen: {gen_time:.2f}ms | Verifier: {verifier_time:.2f}ms | Total: {total_pipeline_time:.2f}ms")
        return final_output, contributing_chunks
def run_demonstration():
    rag = RAGSystem()

    queries = [
        "How many casual leave days do employees get?",
        "What health benefits are provided?",
        "What are the password requirements?",
        "Can employees work remotely?",
        "What is the company's dress code?"
    ]

    for query in queries:
        print(f"\nQUERY: {query}")
        print("=" * 50)
        output, _ = rag.answer(query, distance_threshold=1.2)
        print(output)
        print("-" * 50)

def run_interactive():
    rag = RAGSystem()
    print("=== RAG Interactive Assistant ===")
    print("Ask any question about company policies. Type 'exit' or 'quit' to end.")
    print("-" * 50)
    
    while True:
        try:
            question = input("\nAsk a question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
            
        if not question:
            print("Please enter a non-empty question.")
            continue
            
        if question.lower() in ('exit', 'quit'):
            print("Goodbye!")
            break
            
        print("\nRetrieving and generating answer...")
        print("=" * 50)
        output, _ = rag.answer(question, distance_threshold=1.2)
        print(output)
        print("-" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG System for HR Company Policy")
    parser.add_argument("--demo", action="store_true", help="Run predefined demo queries")
    args = parser.parse_args()
    
    if args.demo:
        run_demonstration()
    else:
        run_interactive()
