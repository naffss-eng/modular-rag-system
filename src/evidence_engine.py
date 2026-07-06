import re
from typing import List, Dict, Tuple, Optional
from src.layer2_validator import ParsedQuery, QueryIntent, clean_and_stem, stems_match
from src.config import config as val_config

class EvidenceEngine:
    @staticmethod
    def is_comparison_query(question: str, parsed_query: Optional[ParsedQuery] = None) -> bool:
        """
        Detects if the query is a comparison-style query based on keywords and intent.
        """
        if parsed_query and parsed_query.intent == QueryIntent.COMPARISON:
            return True
            
        q = question.lower().strip()
        keywords = [
            "compare", "comparison", "difference", "vs", "versus", "different", 
            "more than", "less than", "greater than", "fewer than", "distinguish",
            "differ", "both", "either", "contrast"
        ]
        return any(kw in q for kw in keywords)

    @staticmethod
    def get_adaptive_top_k(question: str, parsed_query: Optional[ParsedQuery] = None) -> int:
        """
        Determines the adaptive top_k retrieval size based on query properties and configuration.
        """
        if EvidenceEngine.is_comparison_query(question, parsed_query):
            return val_config.ADAPTIVE_TOP_K.get("COMPARISON", 15)
            
        intent = parsed_query.intent if parsed_query else None
        if intent == QueryIntent.SUMMARY:
            return val_config.ADAPTIVE_TOP_K.get("SUMMARY", 10)
        elif intent == QueryIntent.PROCEDURE:
            return val_config.ADAPTIVE_TOP_K.get("PROCEDURE", 8)
            
        return val_config.ADAPTIVE_TOP_K.get("STANDARD", 3)

    @staticmethod
    def calculate_selection_score(
        score: float, 
        chunk: dict, 
        parsed_query: Optional[ParsedQuery] = None
    ) -> float:
        """
        Calculates a refined selection score combining CGS score, semantic distance, 
        and explicit query keyword coverage.
        """
        selection_score = score
        
        if parsed_query:
            chunk_text = chunk.get("text", "").lower()
            chunk_stems = set(clean_and_stem(chunk_text))
            
            # Calculate query keyword coverage (subjects and qualifiers)
            query_keywords = parsed_query.subjects + parsed_query.qualifiers
            matched = 0
            for kw in query_keywords:
                if any(stems_match(kw, cs) for cs in chunk_stems):
                    matched += 1
            
            coverage = matched / len(query_keywords) if query_keywords else 0.0
            
            # Refined blend score: 70% CGS/base relevance, 30% explicit query keyword coverage
            selection_score = 0.7 * selection_score + 0.3 * coverage
            
        return selection_score

    @staticmethod
    def group_and_rank_by_document(
        scored_chunks: List[Tuple[float, dict]],
        parsed_query: Optional[ParsedQuery] = None
    ) -> Dict[str, List[Tuple[float, dict]]]:
        """
        Groups scored chunks by their document_id/source and ranks them by their selection score descending.
        """
        grouped = {}
        for score, chunk in scored_chunks:
            meta = chunk.get("metadata") or {}
            # Fallback chain for identifying unique documents
            doc_id = (
                chunk.get("document_id") or 
                meta.get("document_id") or 
                chunk.get("source") or 
                meta.get("source") or 
                "unknown_doc"
            )
            if doc_id not in grouped:
                grouped[doc_id] = []
            
            # Apply the refined selection score
            refined_score = EvidenceEngine.calculate_selection_score(score, chunk, parsed_query)
            grouped[doc_id].append((refined_score, chunk))
            
        # Sort each document's list of chunks by selection score descending
        for doc_id in grouped:
            grouped[doc_id].sort(key=lambda x: x[0], reverse=True)
            
        return grouped

    @staticmethod
    def select_highest_quality_evidence(
        grouped_chunks: Dict[str, List[Tuple[float, dict]]], 
        max_chunks_per_doc: int = 2,
        min_score: float = 0.30,
        parsed_query: Optional[ParsedQuery] = None
    ) -> List[dict]:
        """
        Selects the top N highest-quality chunks from each document group.
        Ensures each target document contributes at least one chunk if available.
        Allows non-target document chunks only under stricter relevance constraints.
        """
        selected_chunks = []
        target_docs = parsed_query.target_documents if parsed_query else []
        
        # 1. First, make sure each target document contributes at least one chunk (if available)
        contributed_targets = set()
        if target_docs:
            for doc_id, items in grouped_chunks.items():
                matches_target = any(t in doc_id or doc_id in t for t in target_docs)
                if matches_target and items:
                    best_score, best_chunk = items[0]
                    if best_score >= 0.10:  # low threshold to guarantee target evidence
                        selected_chunks.append(best_chunk)
                        contributed_targets.add(doc_id)
        
        # 2. Select remaining chunks
        for doc_id, items in grouped_chunks.items():
            is_target = any(t in doc_id or doc_id in t for t in target_docs) if target_docs else False
            
            if target_docs:
                if is_target:
                    start_idx = 1 if doc_id in contributed_targets else 0
                    count = start_idx
                    for score, chunk in items[start_idx:]:
                        if score >= min_score:
                            selected_chunks.append(chunk)
                            count += 1
                            if count >= max_chunks_per_doc:
                                break
                else:
                    # Non-target document: only allow high-quality cross-document references (score >= 0.50)
                    for score, chunk in items:
                        if score >= 0.50:
                            selected_chunks.append(chunk)
                            break
            else:
                # No explicit target documents: fallback to standard behaviour
                count = 0
                for score, chunk in items:
                    if score >= min_score:
                        selected_chunks.append(chunk)
                        count += 1
                        if count >= max_chunks_per_doc:
                            break
                            
        return selected_chunks

    @staticmethod
    def remove_duplicate_or_overlapping_chunks(chunks: List[dict]) -> List[dict]:
        """
        Deduplicates chunks by chunk_id and filters out overlapping/redundant chunk texts.
        Preserves all structured metadata internally.
        """
        seen_ids = set()
        unique_chunks = []
        for chunk in chunks:
            c_id = chunk.get("chunk_id") or chunk.get("id")
            if c_id not in seen_ids:
                seen_ids.add(c_id)
                unique_chunks.append(chunk)
        
        # Substring redundancy check: remove chunks fully contained in longer chunks
        final_chunks = []
        # Sort by text length descending so we keep longer text in case of overlap
        unique_chunks.sort(key=lambda x: len(x.get("text", "")), reverse=True)
        for chunk in unique_chunks:
            text = chunk.get("text", "").strip()
            if not text:
                continue
            is_redundant = False
            for selected in final_chunks:
                selected_text = selected.get("text", "").strip()
                if text in selected_text:
                    is_redundant = True
                    break
            if not is_redundant:
                final_chunks.append(chunk)
                
        return final_chunks

    @staticmethod
    def construct_evidence_context(chunks: List[dict]) -> str:
        """
        Groups chunks by source and formats the final evidence context with clear headers.
        Converts to formatted text only at this final context-construction stage.
        """
        grouped = {}
        for chunk in chunks:
            source = chunk.get("source") or chunk.get("document_id") or "Unknown Document"
            if source not in grouped:
                grouped[source] = []
            grouped[source].append(chunk.get("text", ""))
            
        context_parts = []
        for source, texts in grouped.items():
            context_parts.append(f"=== DOCUMENT: {source} ===")
            for i, text in enumerate(texts):
                context_parts.append(f"[Section {i+1}]\n{text.strip()}")
            context_parts.append("")  # Empty line separator
            
        return "\n".join(context_parts).strip()
