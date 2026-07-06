import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import unittest.mock as mock
import urllib.error
import urllib.request
import json

from src.query_rewriter import QueryRewriter, RewriteResult, RewriteValidator, RewriteCache
from src.layer2_validator import ParsedQuery, QueryIntent
from src.config import config as val_config
from src.answer_question import RAGSystem

class TestQueryRewriter(unittest.TestCase):
    def test_prompt_generation_and_metadata_formatting(self):
        # Verify that prompt is properly formatted with metadata and query
        rewriter = QueryRewriter()
        metadata = ["Finance Policy", "Travel Reimbursements", "Meals"]
        query = "Can I claim food money?"
        
        # Verify bounding formats alphabetically
        metadata_str = rewriter._format_and_bound_metadata(metadata)
        self.assertEqual(metadata_str, "- Finance Policy\n- Meals\n- Travel Reimbursements")
        
        expected_prompt = rewriter.PROMPT_TEMPLATE.format(metadata_str=metadata_str, question=query)
        self.assertIn("Can I claim food money?", expected_prompt)

    def test_metadata_bounding_limits(self):
        rewriter = QueryRewriter()
        
        # 1. Truncation test: entries > 50 characters
        long_title = "A" * 60
        res = rewriter._format_and_bound_metadata([long_title])
        self.assertEqual(res, f"- {'A' * 50}")
        
        # 2. Caps test: unique entries capped at 5
        many_titles = ["Title 1", "Title 2", "Title 3", "Title 4", "Title 5", "Title 6"]
        res = rewriter._format_and_bound_metadata(many_titles)
        self.assertEqual(res.count("-"), 5) # strictly capped at 5
        self.assertNotIn("Title 6", res)   # sorted alphabetically, Title 6 gets truncated out

    def test_output_normalization(self):
        rewriter = QueryRewriter()
        # 1. Strip quotes
        self.assertEqual(rewriter._normalize_output('"What is the meal limit?"'), "What is the meal limit?")
        self.assertEqual(rewriter._normalize_output("'What is the meal limit?'"), "What is the meal limit?")
        self.assertEqual(rewriter._normalize_output('`What is the meal limit?`'), "What is the meal limit?")
        # 2. Strip markdown bold
        self.assertEqual(rewriter._normalize_output('**What is the meal limit?**'), "What is the meal limit?")
        self.assertEqual(rewriter._normalize_output('*What is the meal limit?*'), "What is the meal limit?")
        # 3. Strip prefix
        self.assertEqual(rewriter._normalize_output('Rewrite: What is the meal limit?'), "What is the meal limit?")
        self.assertEqual(rewriter._normalize_output('Optimized Search Query: What is the meal limit?'), "What is the meal limit?")
        # 4. Take first line of multi-line
        self.assertEqual(rewriter._normalize_output('What is the meal limit?\nReason: ...'), "What is the meal limit?")

    @mock.patch("urllib.request.urlopen")
    def test_successful_rewrite(self, mock_urlopen):
        # Mock successful Ollama API response
        mock_response = mock.MagicMock()
        mock_response.read.return_value = json.dumps({"response": 'Optimized Search Query: "What is the daily meal reimbursement limit?"'}).encode("utf-8")
        mock_response.__enter__.return_value = mock_response
        mock_urlopen.return_value = mock_response
        
        rewriter = QueryRewriter()
        res = rewriter.rewrite("What's the daily food cap?")
        
        self.assertIsInstance(res, RewriteResult)
        self.assertEqual(res.rewritten_query, "What is the daily meal reimbursement limit?")
        self.assertTrue(res.success)
        self.assertTrue(res.rewrite_changed)
        self.assertEqual(res.source, "PHI3")

    @mock.patch("urllib.request.urlopen")
    def test_rewrite_timeout_fallback(self, mock_urlopen):
        # Mock timeout exception
        mock_urlopen.side_effect = TimeoutError("Request timed out")
        
        rewriter = QueryRewriter()
        res = rewriter.rewrite("What's the daily food cap?")
        
        self.assertIsInstance(res, RewriteResult)
        self.assertEqual(res.rewritten_query, "What's the daily food cap?")
        self.assertFalse(res.success)
        self.assertEqual(res.source, "ORIGINAL")
        self.assertEqual(res.error_reason, "TIMEOUT")

    @mock.patch("urllib.request.urlopen")
    def test_phi3_unavailable_fallback(self, mock_urlopen):
        # Mock URLError (Ollama down)
        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")
        
        rewriter = QueryRewriter()
        res = rewriter.rewrite("What's the daily food cap?")
        
        self.assertIsInstance(res, RewriteResult)
        self.assertEqual(res.rewritten_query, "What's the daily food cap?")
        self.assertFalse(res.success)
        self.assertEqual(res.source, "ORIGINAL")
        self.assertEqual(res.error_reason, "OLLAMA_OFFLINE")

    @mock.patch("urllib.request.urlopen")
    def test_malformed_json_fallback(self, mock_urlopen):
        # Mock malformed response
        mock_response = mock.MagicMock()
        mock_response.read.return_value = b"invalid json response"
        mock_response.__enter__.return_value = mock_response
        mock_urlopen.return_value = mock_response
        
        rewriter = QueryRewriter()
        res = rewriter.rewrite("What's the daily food cap?")
        
        self.assertIsInstance(res, RewriteResult)
        self.assertEqual(res.rewritten_query, "What's the daily food cap?")
        self.assertFalse(res.success)
        self.assertEqual(res.source, "ORIGINAL")
        self.assertEqual(res.error_reason, "MALFORMED_JSON")

class TestRewriteValidator(unittest.TestCase):
    def test_valid_rewrite_preserves(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.NUMERIC_QUERY, subjects=["meal"], target_documents=["finance_policy.txt"])
        
        # Valid rephrase
        self.assertTrue(validator.validate(
            "Can I claim ₹3000 per day for travel meals?",
            "Is ₹3000 allowed daily for travel food?",
            parsed_query
        ))

    def test_number_mismatch_fails(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.NUMERIC_QUERY, subjects=["meal"])
        
        # Mismatched numbers (3000 vs 2500)
        self.assertFalse(validator.validate(
            "Can I claim ₹3000 per day for travel meals?",
            "Is ₹2500 allowed daily for travel food?",
            parsed_query
        ))

    def test_currency_mismatch_fails(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.NUMERIC_QUERY, subjects=["meal"])
        
        # Mismatched currency (₹ vs $)
        self.assertFalse(validator.validate(
            "Can I claim ₹3000 per day for travel meals?",
            "Is $3000 allowed daily for travel food?",
            parsed_query
        ))

    def test_percentage_mismatch_fails(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        
        # Mismatched percent
        self.assertFalse(validator.validate(
            "Is there a 10% penalty for violations?",
            "Is there a 5% penalty for violations?",
            parsed_query
        ))

    def test_acronym_mismatch_fails(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.BOOLEAN_QUERY)
        
        # Mismatched acronym (MFA vs VPN)
        self.assertFalse(validator.validate(
            "Is MFA mandatory?",
            "Is VPN mandatory?",
            parsed_query
        ))

    def test_boolean_polarity_mismatch_fails(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.BOOLEAN_QUERY)
        
        # Inverted polarity (allowed vs prohibited)
        self.assertFalse(validator.validate(
            "Is password sharing allowed?",
            "Is password sharing prohibited?",
            parsed_query
        ))

    def test_target_doc_mismatch_fails(self):
        validator = RewriteValidator()
        # Original targets remote_work_agreement
        parsed_query = ParsedQuery(intent=QueryIntent.COMPARISON, target_documents=["remote_work_agreement.pdf"])
        
        # Rewritten forgets the remote work agreement reference
        self.assertFalse(validator.validate(
            "Compare Company Policy and Remote Work Agreement.",
            "Compare Company Policy guidelines.",
            parsed_query
        ))

    def test_expression_normalization_equivalency(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.NUMERIC_QUERY)
        
        # Rs. 2500 vs 2500 rupees vs ₹2500 (equivalent)
        self.assertTrue(validator.validate(
            "Can I claim Rs. 2500?",
            "Can I claim 2500 rupees?",
            parsed_query
        ))
        self.assertTrue(validator.validate(
            "Can I claim ₹2500?",
            "Can I claim Rs. 2500?",
            parsed_query
        ))

        # ten percent vs 10% (equivalent)
        self.assertTrue(validator.validate(
            "Limit is ten percent.",
            "Limit is 10%.",
            parsed_query
        ))

    def test_entity_preservation_failures(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        
        # 1. PERSON mismatch (Alice -> Bob)
        self.assertFalse(validator.validate(
            "Does Alice work at NovaTech?",
            "Does Bob work at NovaTech?",
            parsed_query
        ))

        # 2. ORGANIZATION mismatch (NovaTech -> Microsoft)
        self.assertFalse(validator.validate(
            "Who runs NovaTech?",
            "Who runs Microsoft?",
            parsed_query
        ))

    def test_logical_operator_preservation_failures(self):
        validator = RewriteValidator()
        parsed_query = ParsedQuery(intent=QueryIntent.BOOLEAN_QUERY)
        
        # 1. AND -> OR change
        self.assertFalse(validator.validate(
            "Can I claim meals and accommodation?",
            "Can I claim meals or accommodation?",
            parsed_query
        ))

        # 2. ONLY drop
        self.assertFalse(validator.validate(
            "Can only employees claim expenses?",
            "Can employees claim expenses?",
            parsed_query
        ))

class TestRewriteCache(unittest.TestCase):
    def test_cache_hits_and_misses_and_insertion(self):
        cache = RewriteCache(max_size=3)
        doc_hash = "hash_v1"
        res1 = RewriteResult(
            original_query="What is the meal limit?",
            rewritten_query="What is the meal reimbursement limit?",
            success=True,
            rewrite_changed=True,
            used_metadata=False,
            latency_ms=10.0,
            model_name="phi3",
            source="PHI3"
        )
        
        # Initial state
        self.assertIsNone(cache.get("What is the meal limit?", doc_hash))
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hits, 0)
        
        # Insert
        cache.set("What is the meal limit?", doc_hash, res1)
        self.assertEqual(cache.current_cache_size, 1)
        
        # Hit check
        cached_res = cache.get("What is the meal limit?", doc_hash)
        self.assertIsNotNone(cached_res)
        self.assertEqual(cached_res.rewritten_query, "What is the meal reimbursement limit?")
        self.assertEqual(cache.hits, 1)

    def test_cache_normalized_query_matching(self):
        cache = RewriteCache(max_size=3)
        doc_hash = "hash_v1"
        res1 = RewriteResult(
            original_query="What is the meal limit?",
            rewritten_query="What is the meal reimbursement limit?",
            success=True,
            rewrite_changed=True,
            used_metadata=False,
            latency_ms=10.0,
            model_name="phi3",
            source="PHI3"
        )
        
        cache.set("What is the meal limit?", doc_hash, res1)
        
        # Access with different casing/spacing
        cached_res = cache.get("   WHAT    is   the   MEAL   LIMIT?   ", doc_hash)
        self.assertIsNotNone(cached_res)
        self.assertEqual(cached_res.rewritten_query, "What is the meal reimbursement limit?")

    def test_cache_lru_eviction(self):
        cache = RewriteCache(max_size=2)
        doc_hash = "hash_v1"
        
        res1 = RewriteResult("q1", "r1", True, True, False, 5.0, "phi3", "PHI3")
        res2 = RewriteResult("q2", "r2", True, True, False, 5.0, "phi3", "PHI3")
        res3 = RewriteResult("q3", "r3", True, True, False, 5.0, "phi3", "PHI3")
        
        # Insert q1, q2
        cache.set("q1", doc_hash, res1)
        cache.set("q2", doc_hash, res2)
        self.assertEqual(cache.current_cache_size, 2)
        
        # Access q1 to make it most recently used
        cache.get("q1", doc_hash)
        
        # Insert q3 (should evict q2 because it's least recently used)
        cache.set("q3", doc_hash, res3)
        self.assertEqual(cache.current_cache_size, 2)
        self.assertEqual(cache.evictions, 1)
        
        # Verify q2 is evicted
        self.assertIsNone(cache.get("q2", doc_hash))
        # Verify q1 and q3 remain
        self.assertIsNotNone(cache.get("q1", doc_hash))
        self.assertIsNotNone(cache.get("q3", doc_hash))

    def test_cache_duplicate_insertion_reorders(self):
        cache = RewriteCache(max_size=2)
        doc_hash = "hash_v1"
        res1 = RewriteResult("q1", "r1", True, True, False, 5.0, "phi3", "PHI3")
        res2 = RewriteResult("q2", "r2", True, True, False, 5.0, "phi3", "PHI3")
        res3 = RewriteResult("q1", "r1_new", True, True, False, 5.0, "phi3", "PHI3")
        res4 = RewriteResult("q4", "r4", True, True, False, 5.0, "phi3", "PHI3")
        
        cache.set("q1", doc_hash, res1)
        cache.set("q2", doc_hash, res2)
        
        # Insert duplicate (updates q1, makes it MRU)
        cache.set("q1", doc_hash, res3)
        
        # Insert q4 (should evict q2, keeping q1)
        cache.set("q4", doc_hash, res4)
        self.assertIsNone(cache.get("q2", doc_hash))
        self.assertIsNotNone(cache.get("q1", doc_hash))

    def test_cache_invalidation_on_hash_change(self):
        cache = RewriteCache(max_size=5)
        res1 = RewriteResult("q1", "r1", True, True, False, 5.0, "phi3", "PHI3")
        
        # Set with hash_v1
        cache.set("q1", "hash_v1", res1)
        self.assertEqual(cache.current_cache_size, 1)
        
        # Read or write with hash_v2 (should invalidate and clear)
        self.assertIsNone(cache.get("q1", "hash_v2"))
        self.assertEqual(cache.current_cache_size, 0)

    def test_cache_failure_recovery(self):
        cache = RewriteCache(max_size=5)
        
        # Mock self._cache.get to throw an exception to simulate failure
        with mock.patch.object(cache._cache, "get", side_effect=RuntimeError("Cache corrupt")):
            # Retrieve should return None gracefully without raising
            res = cache.get("q1", "hash_v1")
            self.assertIsNone(res)

class TestAdaptiveRetrievalLoop(unittest.TestCase):
    def setUp(self):
        # Force enable query rewriter config during testing
        val_config.ENABLE_QUERY_REWRITER = True
        self.rag = RAGSystem(api_key=None)

    def tearDown(self):
        # Restore isolation after test finishes
        val_config.ENABLE_QUERY_REWRITER = False

    def test_high_confidence_path(self):
        # If min distance is low, it should immediately return original chunks without invoking rewrite
        mock_chunks = [{"chunk_id": "c1", "distance": 0.40, "text": "Some text"}]
        self.rag.retriever.retrieve = mock.Mock(return_value=mock_chunks)
        self.rag.query_rewriter.rewrite = mock.Mock()
        
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        result = self.rag._retrieve_with_adaptive_loop("test query", parsed_query, top_k=1)
        
        self.assertEqual(result, mock_chunks)
        self.rag.query_rewriter.rewrite.assert_not_called()
        self.assertEqual(self.rag.rewrite_attempts, 0)

    def test_low_confidence_cache_hit(self):
        # Low confidence but query is in cache
        mock_chunks = [{"chunk_id": "c1", "distance": 0.85, "text": "Original text"}]
        self.rag.retriever.retrieve = mock.Mock(side_effect=[
            mock_chunks,  # initial retrieval
            [{"chunk_id": "c2", "distance": 0.50, "text": "Rewritten text"}] # second retrieval
        ])
        
        # Pre-seed cache
        doc_hash = self.rag.retriever.get_collection_hash()
        cached_rewrite = RewriteResult(
            original_query="What's the daily food cap?",
            rewritten_query="What is the daily meal reimbursement limit?",
            success=True,
            rewrite_changed=True,
            used_metadata=False,
            latency_ms=10.0,
            model_name="phi3",
            source="PHI3"
        )
        self.rag.rewrite_cache.set("What's the daily food cap?", doc_hash, cached_rewrite)
        
        self.rag.query_rewriter.rewrite = mock.Mock()
        self.rag.rewrite_validator.validate = mock.Mock(return_value=True)
        
        parsed_query = ParsedQuery(intent=QueryIntent.NUMERIC_QUERY, subjects=["meal"])
        result = self.rag._retrieve_with_adaptive_loop("What's the daily food cap?", parsed_query, top_k=1)
        
        # Verify second retrieval chunks returned
        self.assertEqual(result[0]["chunk_id"], "c2")
        self.assertEqual(self.rag.cache_hits, 1)
        self.rag.query_rewriter.rewrite.assert_not_called()

    def test_low_confidence_cache_miss_rewrite_success(self):
        # Misses cache, rewrites, validates, runs second retrieval, new is better -> returns new
        mock_chunks = [{"chunk_id": "c1", "distance": 0.85, "text": "Original text"}]
        mock_new_chunks = [{"chunk_id": "c2", "distance": 0.40, "text": "Rewritten text"}]
        
        self.rag.retriever.retrieve = mock.Mock(side_effect=[
            mock_chunks,      # initial retrieval
            mock_new_chunks   # second retrieval
        ])
        
        rewrite_res = RewriteResult(
            original_query="q1",
            rewritten_query="q2",
            success=True,
            rewrite_changed=True,
            used_metadata=False,
            latency_ms=15.0,
            model_name="phi3",
            source="PHI3"
        )
        self.rag.query_rewriter.rewrite = mock.Mock(return_value=rewrite_res)
        self.rag.rewrite_validator.validate = mock.Mock(return_value=True)
        
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        result = self.rag._retrieve_with_adaptive_loop("q1", parsed_query, top_k=1)
        
        self.assertEqual(result, mock_new_chunks)
        self.assertEqual(self.rag.cache_misses, 1)
        self.assertEqual(self.rag.rewrite_attempts, 1)
        self.assertEqual(self.rag.rewrite_successes, 1)
        self.assertEqual(self.rag.second_retrievals, 1)
        self.assertEqual(self.rag.rewritten_retrieval_selected, 1)

    def test_rewrite_unchanged_skips_validation(self):
        # Rewriter output matches input -> should skip validator and second retrieval
        mock_chunks = [{"chunk_id": "c1", "distance": 0.85, "text": "Original text"}]
        self.rag.retriever.retrieve = mock.Mock(return_value=mock_chunks)
        
        rewrite_res = RewriteResult(
            original_query="q1",
            rewritten_query="q1",  # unchanged
            success=True,
            rewrite_changed=False,
            used_metadata=False,
            latency_ms=5.0,
            model_name="phi3",
            source="ORIGINAL"
        )
        self.rag.query_rewriter.rewrite = mock.Mock(return_value=rewrite_res)
        self.rag.rewrite_validator.validate = mock.Mock()
        
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        result = self.rag._retrieve_with_adaptive_loop("q1", parsed_query, top_k=1)
        
        self.assertEqual(result, mock_chunks)
        self.assertEqual(self.rag.rewrite_skipped, 1)
        self.rag.rewrite_validator.validate.assert_not_called()

    def test_validator_rejection_falls_back(self):
        # Validator returns False -> should return original chunks
        mock_chunks = [{"chunk_id": "c1", "distance": 0.85, "text": "Original text"}]
        self.rag.retriever.retrieve = mock.Mock(return_value=mock_chunks)
        
        rewrite_res = RewriteResult(
            original_query="q1",
            rewritten_query="q2",
            success=True,
            rewrite_changed=True,
            used_metadata=False,
            latency_ms=10.0,
            model_name="phi3",
            source="PHI3"
        )
        self.rag.query_rewriter.rewrite = mock.Mock(return_value=rewrite_res)
        self.rag.rewrite_validator.validate = mock.Mock(return_value=False)
        
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        result = self.rag._retrieve_with_adaptive_loop("q1", parsed_query, top_k=1)
        
        self.assertEqual(result, mock_chunks)
        self.assertEqual(self.rag.rewrite_validation_failures, 1)

    def test_second_retrieval_worse_retains_original(self):
        # Second retrieval distance is worse -> should retain original chunks
        mock_chunks = [{"chunk_id": "c1", "distance": 0.70, "text": "Original text"}]
        mock_new_chunks = [{"chunk_id": "c2", "distance": 0.85, "text": "Worse text"}]
        
        self.rag.retriever.retrieve = mock.Mock(side_effect=[
            mock_chunks,
            mock_new_chunks
        ])
        
        rewrite_res = RewriteResult(
            original_query="q1",
            rewritten_query="q2",
            success=True,
            rewrite_changed=True,
            used_metadata=False,
            latency_ms=10.0,
            model_name="phi3",
            source="PHI3"
        )
        self.rag.query_rewriter.rewrite = mock.Mock(return_value=rewrite_res)
        self.rag.rewrite_validator.validate = mock.Mock(return_value=True)
        
        parsed_query = ParsedQuery(intent=QueryIntent.INFORMATION_REQUEST)
        result = self.rag._retrieve_with_adaptive_loop("q1", parsed_query, top_k=1)
        
        self.assertEqual(result, mock_chunks)
        self.assertEqual(self.rag.original_retrieval_retained, 1)

if __name__ == "__main__":
    unittest.main()
