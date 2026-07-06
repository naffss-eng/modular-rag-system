import hashlib
import json
import urllib.request
import urllib.error
import re
import time
from dataclasses import dataclass
from typing import Optional, List, Dict, Set
from src.layer2_validator import ParsedQuery
from src.config import config as val_config

@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    success: bool
    rewrite_changed: bool
    used_metadata: bool
    latency_ms: float
    model_name: str
    source: str                     # "PHI3", "CACHE", or "ORIGINAL"
    error_reason: Optional[str] = None


from collections import OrderedDict

class RewriteCache:
    """
    Rewrite Cache component for Backend v2.0.
    Caches successfully validated query rewrites keyed by query and document collection hash.
    Uses collections.OrderedDict for deterministic O(1) LRU eviction.
    """
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache: OrderedDict = OrderedDict()
        self.current_collection_hash: Optional[str] = None
        
        # Telemetry counters
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _normalize_query(self, query: str) -> str:
        """
        Collapses spaces, trims, and lowercases the query.
        """
        cleaned = query.strip().lower()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        return cleaned

    def get_cache_key(self, original_query: str, document_collection_hash: str) -> str:
        """
        Generates a unique lookup key binding the query to the specific document set.
        """
        normalized = self._normalize_query(original_query)
        combined = f"{normalized}||{document_collection_hash}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    def get(self, original_query: str, document_collection_hash: str) -> Optional[RewriteResult]:
        """
        Retrieves a cached rewrite if present.
        Ensures auto-invalidation if the document collection hash changes.
        """
        try:
            if self.current_collection_hash != document_collection_hash:
                self.clear()
                self.current_collection_hash = document_collection_hash
                self.misses += 1
                return None

            key = self.get_cache_key(original_query, document_collection_hash)
            if key in self._cache:
                # Move accessed item to end to maintain LRU order
                self._cache.move_to_end(key)
                self.hits += 1
                return self._cache[key]
            
            self.misses += 1
            return None
        except Exception as e:
            print(f"[RewriteCache] [Warning] Error reading cache: {e}")
            return None

    def set(self, original_query: str, document_collection_hash: str, result: RewriteResult) -> None:
        """
        Stores a validated rewrite result in the cache.
        Only successful, non-fallback results should be cached.
        """
        try:
            if not result.success or result.source == "ORIGINAL":
                return

            if self.current_collection_hash != document_collection_hash:
                self.clear()
                self.current_collection_hash = document_collection_hash

            key = self.get_cache_key(original_query, document_collection_hash)
            
            if key in self._cache:
                self._cache[key] = result
                self._cache.move_to_end(key)
                return

            if len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)
                self.evictions += 1

            self._cache[key] = result
        except Exception as e:
            print(f"[RewriteCache] [Warning] Error writing cache: {e}")

    def clear(self) -> None:
        """
        Clears the in-memory cache when document workspace modifications occur.
        """
        try:
            self._cache.clear()
        except Exception as e:
            print(f"[RewriteCache] [Warning] Error clearing cache: {e}")

    @property
    def current_cache_size(self) -> int:
        return len(self._cache)


class RewriteValidator:
    """
    Rewrite Validator component for Backend v2.0.
    Verifies that rewritten queries preserve critical constraints of the original question.
    """
    def validate(self, original_query: str, rewritten_query: str, parsed_query: ParsedQuery) -> bool:
        """
        Ensures that critical entities, currencies, numbers, proper nouns, and boolean intent match exactly.
        """
        # Helper: Normalize expressions (written numbers, currencies, percentages)
        def normalize_expressions(text: str) -> str:
            t = text.lower()
            
            # 1. Normalize written digits 1-10 to standard digits
            num_map = {
                "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"
            }
            for word, digit in num_map.items():
                t = re.sub(rf'\b{word}\b', digit, t)
                
            # 2. Normalize currencies (with spaces around to ensure word boundaries)
            t = re.sub(r'₹|rs\.?|rupees|rupee', ' inr ', t)
            t = re.sub(r'\$|dollars|dollar', ' usd ', t)
            
            # 3. Normalize percentages
            t = re.sub(r'percent|%', ' pct ', t)
            
            # 4. Remove comma delimiters from numbers (e.g. 1,20,000 -> 120000)
            t = t.replace(",", "")
            
            return t

        orig_norm = normalize_expressions(original_query)
        rewr_norm = normalize_expressions(rewritten_query)

        # 1. Compare numeric values (using normalized text)
        def extract_numbers(text: str) -> List[str]:
            return re.findall(r'\b\d+(?:\.\d+)?\b', text)

        orig_numbers = extract_numbers(orig_norm)
        rewr_numbers = extract_numbers(rewr_norm)
        if sorted(orig_numbers) != sorted(rewr_numbers):
            return False

        # 2. Compare currencies (using normalized text)
        for curr in ["inr", "usd", "eur", "gbp", "euro", "euros"]:
            if (curr in orig_norm) != (curr in rewr_norm):
                return False

        # 3. Compare percentages (using normalized text)
        def extract_pct_numbers(text: str) -> List[str]:
            matches = re.findall(r'\b\d+(?:\.\d+)?\s*pct\b', text)
            normalized = []
            for m in matches:
                digits = re.search(r'\d+(?:\.\d+)?', m)
                if digits:
                    normalized.append(digits.group(0))
            return normalized

        orig_pct = extract_pct_numbers(orig_norm)
        rewr_pct = extract_pct_numbers(rewr_norm)
        if sorted(orig_pct) != sorted(rewr_pct):
            return False

        # 4. Check for dates, years, and months
        months = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
        for month in months:
            pattern = rf'\b{month}\b'
            if bool(re.search(pattern, orig_norm)) != bool(re.search(pattern, rewr_norm)):
                return False

        # 5. Check for proper nouns / Named Entities (PERSON, ORG, DOCUMENT)
        def extract_proper_nouns(text: str) -> Set[str]:
            words = text.strip().split()
            proper_nouns = set()
            for i, word in enumerate(words):
                clean_word = re.sub(r'[^\w]', '', word)
                if not clean_word or len(clean_word) <= 2:
                    continue
                # Exclude logical operators and currency tokens
                if clean_word.lower() in ["and", "only", "except", "without", "unless", "inr", "usd", "eur", "gbp", "rupees", "dollars", "percent"]:
                    continue
                is_capitalized = clean_word[0].isupper() if clean_word[0].isalpha() else False
                if is_capitalized and (i > 0 or clean_word.lower() in ["novatech", "gemini", "phi3", "ollama"]):
                    proper_nouns.add(clean_word.lower())
            return proper_nouns

        orig_proper = extract_proper_nouns(original_query)
        for noun in orig_proper:
            if noun not in rewr_norm:
                return False

        # Known Document Titles and Technical Acronyms
        doc_titles = ["company policy", "remote work agreement", "conduct policy", "finance policy", "it security policy"]
        for title in doc_titles:
            if (title in orig_norm) != (title in rewr_norm):
                return False

        acronyms = ["mfa", "vpn", "byod", "pf", "hr", "it"]
        for acr in acronyms:
            pattern = rf'\b{acr}\b'
            if bool(re.search(pattern, orig_norm)) != bool(re.search(pattern, rewr_norm)):
                return False

        # 6. Check for Boolean Polarity / Negation
        negations = ["not", "no", "never", "none", "prohibit", "prohibited", "ban", "banned", "exclude", "excluded", "illegal", "unauthorized", "prohibition"]
        orig_has_neg = any(rf"\b{neg}\b" in orig_norm for neg in negations) or "prohibit" in orig_norm or "ban" in orig_norm or "unauthorized" in orig_norm
        rewr_has_neg = any(rf"\b{neg}\b" in rewr_norm for neg in negations) or "prohibit" in rewr_norm or "ban" in rewr_norm or "unauthorized" in rewr_norm
        
        orig_not_count = orig_norm.count("not") + orig_norm.count("no ") + orig_norm.count("never")
        rewr_not_count = rewr_norm.count("not") + rewr_norm.count("no ") + rewr_norm.count("never")
        
        if (orig_not_count > 0) != (rewr_not_count > 0):
            return False
            
        if orig_has_neg != rewr_has_neg:
            return False

        # 7. Target Documents extraction match
        if parsed_query and parsed_query.target_documents:
            for doc in parsed_query.target_documents:
                doc_clean = doc.lower().replace("_", " ").replace(".txt", "").replace(".pdf", "")
                words = [w for w in doc_clean.split() if len(w) > 3]
                original_had_doc = any(w in orig_norm for w in words)
                if original_had_doc:
                    if not any(w in rewr_norm for w in words):
                        return False

        # 8. Preserving logical operators and restrictive keywords
        logical_operators = ["and", "or", "not", "only", "except", "any", "all", "without", "unless"]
        for op in logical_operators:
            pattern = rf'\b{op}\b'
            if bool(re.search(pattern, orig_norm)) != bool(re.search(pattern, rewr_norm)):
                return False

        return True


class QueryRewriter:
    """
    Query Rewriter component for Backend v2.0 using local Phi-3 execution.
    """
    PROMPT_TEMPLATE = """You are a precise Search Query Optimizer. Your task is to rewrite the User Question using terminology and phrasing most likely to appear in the uploaded documents while preserving the user's original meaning and intent.

STRICT CONSTRAINTS:
1. You may change wording, grammar, sentence structure, and terminology to match typical document phrasing.
2. You MUST NEVER change, add, or remove:
   - Any numbers (e.g., 3000, 2500)
   - Any currency symbols or units (e.g., ₹, $, USD, INR)
   - Any dates, percentages, or time limits
   - Any proper nouns, person names, organization names, or specific titles
   - The comparison targets (if comparing items, both must be named)
   - The boolean polarity (do not change positive rules to negative prohibitions)
3. Do NOT answer the question.
4. Do NOT explain your reasoning.
5. Do NOT include any introductory or concluding text (e.g., "Here is the rewritten query:").
6. Output ONLY the rewritten query string.

CONTEXTUAL METADATA (Use these terms if relevant to the query):
{metadata_str}

EXAMPLES:
User: Can I claim ₹3000 per day for travel meals?
Rewrite: Can I claim ₹3000 per day for travel meals?

User: What's the highest speed the network cards can run at under the server guide?
Rewrite: What is the maximum network speed configuration under the server guide?

User Question: {question}
Optimized Search Query:"""

    def __init__(self, model_name: str = "phi3", timeout: float = 10.0):
        # Default to standard ollama name 'phi3:mini' if 'phi3' is specified
        self.model_name = "phi3:mini" if model_name == "phi3" else model_name
        self.timeout = timeout

    def rewrite(self, query: str, metadata: Optional[List[str]] = None) -> RewriteResult:
        """
        Reformulates colloquial search terms using metadata vocabulary cues.
        Returns a structured RewriteResult.
        """
        t0 = time.perf_counter()
        has_metadata = bool(metadata and len(metadata) > 0)
        
        # 1. Bounded Metadata Formatting
        metadata_str = self._format_and_bound_metadata(metadata)

        # 2. Construct Prompt
        prompt = self.PROMPT_TEMPLATE.format(metadata_str=metadata_str, question=query)

        # 3. Call local Ollama API
        url = "http://localhost:11434/api/generate"
        data = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,
            "options": {
                "temperature": 0.0
            }
        }

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                raw_response = res_data.get("response", "").strip()
                
                # 4. Output Normalization
                normalized = self._normalize_output(raw_response)
                latency = (time.perf_counter() - t0) * 1000
                
                if not normalized:
                    print("[QueryRewriter] [Warning] Normalized response was empty. Using original query.")
                    return RewriteResult(
                        original_query=query,
                        rewritten_query=query,
                        success=False,
                        rewrite_changed=False,
                        used_metadata=has_metadata,
                        latency_ms=latency,
                        model_name=self.model_name,
                        source="ORIGINAL",
                        error_reason="EMPTY_NORMALIZATION"
                    )
                    
                changed = (normalized.lower().strip() != query.lower().strip())
                return RewriteResult(
                    original_query=query,
                    rewritten_query=normalized,
                    success=True,
                    rewrite_changed=changed,
                    used_metadata=has_metadata,
                    latency_ms=latency,
                    model_name=self.model_name,
                    source="PHI3"
                )
                
        except urllib.error.URLError as e:
            latency = (time.perf_counter() - t0) * 1000
            print(f"[QueryRewriter] [Warning] Ollama connection error / host unavailable: {e}. Using original query.")
            return self._fallback_result(query, has_metadata, latency, "OLLAMA_OFFLINE")
        except TimeoutError as e:
            latency = (time.perf_counter() - t0) * 1000
            print(f"[QueryRewriter] [Warning] Phi-3 rewrite timed out after {self.timeout}s: {e}. Using original query.")
            return self._fallback_result(query, has_metadata, latency, "TIMEOUT")
        except json.JSONDecodeError as e:
            latency = (time.perf_counter() - t0) * 1000
            print(f"[QueryRewriter] [Warning] Received malformed JSON from Ollama API: {e}. Using original query.")
            return self._fallback_result(query, has_metadata, latency, "MALFORMED_JSON")
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            print(f"[QueryRewriter] [Warning] Unhandled error during query rewrite: {e}. Using original query.")
            return self._fallback_result(query, has_metadata, latency, f"UNHANDLED_ERROR: {str(e)}")

    def _format_and_bound_metadata(self, metadata: Optional[List[str]]) -> str:
        """
        Deduplicates, sorts, and bounds metadata entries to prevent prompt bloat.
        - Maximum unique entries: 5
        - Maximum character length per entry: 50
        """
        if not metadata:
            return "None"
            
        # Clean, truncate, and deduplicate entries
        unique_entries = set()
        for m in metadata:
            if m and isinstance(m, str):
                cleaned = m.strip()
                if cleaned:
                    # Truncate entry to 50 characters max
                    truncated = cleaned[:50].strip()
                    unique_entries.add(truncated)
                    
        if not unique_entries:
            return "None"
            
        # Sort alphabetically for deterministic prompt rendering
        sorted_entries = sorted(list(unique_entries))
        
        # Cap to a maximum of 5 entries
        capped_entries = sorted_entries[:5]
        
        return "\n".join(f"- {entry}" for entry in capped_entries)

    def _fallback_result(self, query: str, has_metadata: bool, latency: float, reason: str) -> RewriteResult:
        """
        Helper returning a structured fallback result for failures.
        """
        return RewriteResult(
            original_query=query,
            rewritten_query=query,
            success=False,
            rewrite_changed=False,
            used_metadata=has_metadata,
            latency_ms=latency,
            model_name=self.model_name,
            source="ORIGINAL",
            error_reason=reason
        )

    def _normalize_output(self, text: str) -> str:
        """
        Cleans, normalizes, and extracts the query from Phi-3 output.
        """
        if not text:
            return ""
            
        # Remove any leading/trailing quotes
        cleaned = text.strip()
        cleaned = re.sub(r'^["\'`]+|["\'`]+$', '', cleaned).strip()
        
        # Remove markdown bold/italic formatting
        cleaned = re.sub(r'\*\*|__|\*|_', '', cleaned).strip()
        
        # Strip any prefix like "Rewrite:" or "Optimized Search Query:"
        for prefix in ["rewrite:", "optimized search query:", "optimized query:", "new query:", "rewritten query:"]:
            pattern = rf'(?i)^{prefix}\s*'
            cleaned = re.sub(pattern, '', cleaned).strip()
            
        # If the model tried to output multiple lines, take the first line
        if "\n" in cleaned:
            cleaned = cleaned.split("\n")[0].strip()
            
        # Clean quotes again in case they were inside markdown/prefixes
        cleaned = re.sub(r'^["\'`]+|["\'`]+$', '', cleaned).strip()
        return cleaned
