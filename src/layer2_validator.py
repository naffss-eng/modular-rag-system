from __future__ import annotations
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Optional
import re
from src.config import config as val_config

class QueryIntent(Enum):
    INFORMATION_REQUEST = "INFORMATION_REQUEST"
    BOOLEAN_QUERY = "BOOLEAN_QUERY"
    NUMERIC_QUERY = "NUMERIC_QUERY"
    COMPARISON = "COMPARISON"
    DEFINITION = "DEFINITION"
    PROCEDURE = "PROCEDURE"
    SUMMARY = "SUMMARY"

@dataclass
class ParsedQuery:
    intent: QueryIntent
    subjects: List[str] = field(default_factory=list)
    qualifiers: List[str] = field(default_factory=list)
    raw_question: str = ""
    target_documents: List[str] = field(default_factory=list)
    numeric_values: List[float] = field(default_factory=list)

def classify_intent(question: str) -> QueryIntent:
    q = question.lower().strip()
    
    # 1. COMPARISON: Diff, versus, compare, more than, less than, cover more
    if re.search(r'\b(difference|compare|versus|vs|different|better|worse)\b', q) or re.search(r'\b(more|less|fewer|greater|lower|higher|older|younger|larger|smaller)\b.*\bthan\b', q):
        return QueryIntent.COMPARISON
    # 2. SUMMARY: Summarize, outline, overview, brief
    if re.search(r'\b(summarize|summary|outline|overview|brief|short summary)\b', q):
        return QueryIntent.SUMMARY
    # 3. NUMERIC_QUERY: Quantity, count, limits, numeric bounds, etc.
    if re.search(r'\b(how many|how much|number of|count of|limit|cap|amount|maximum|minimum|max|min)\b', q):
        return QueryIntent.NUMERIC_QUERY
    # 4. DEFINITION: Meaning of, define, definition, stand for, what does X mean
    if re.search(r'\b(define|definition|meaning of|mean|stands for)\b', q):
        return QueryIntent.DEFINITION
    # 5. PROCEDURE: Step by step, workflow, how to, request procedure
    if re.search(r'\b(how do i|how to|steps to|procedure|process|workflow|steps for|guideline to)\b', q):
        return QueryIntent.PROCEDURE
    # 6. BOOLEAN_QUERY: Yes/No indicators
    if re.search(r'\b(can|could|is|are|do|does|did|should|would|will|allow|permit|eligible|entitled)\b', q) and not re.search(r'\b(how|what|who|why|where|when)\b', q):
        return QueryIntent.BOOLEAN_QUERY
        
    # 7. Default to INFORMATION_REQUEST
    return QueryIntent.INFORMATION_REQUEST

def preprocess_question(question: str) -> ParsedQuery:
    import json
    
    # Enforce string representation
    if not isinstance(question, str):
        question = str(question)
        
    # Check if it is a JSON-wrapped string
    question_stripped = question.strip()
    if (question_stripped.startswith('{') and question_stripped.endswith('}')) or (question_stripped.startswith('[') and question_stripped.endswith(']')):
        try:
            data = json.loads(question_stripped)
            if isinstance(data, dict):
                # Look for wrapper keys
                for key in ["query", "question", "prompt", "input", "text"]:
                    if key in data:
                        question = str(data[key])
                        break
        except Exception:
            pass
            
    # Also strip any prefixes like "query:", "question:", "prompt:", "input:", "text:"
    for key in ["query", "question", "prompt", "input", "text"]:
        pattern = rf'^(?i){key}\s*:\s*'
        question = re.sub(pattern, '', question).strip()

    # Phase-level synonym normalization before tokenization and target doc routing
    phrase_replacements = {
        "work-from-home": "remote",
        "work from home": "remote",
        "wfh": "remote",
        "telework": "remote",
        "telecommuting": "remote",
        "sign-off": "approval",
        "sign off": "approval",
        "sign-in": "login",
        "sign in": "login",
        "scam email": "phishing",
        "scam emails": "phishing",
        "credentials leak": "compromised password",
        "credentials leakage": "compromised password",
        "office hours": "working hours",
        "vacation": "leave"
    }
    question_normalized = question.lower()
    for phrase, replacement in phrase_replacements.items():
        question_normalized = re.sub(rf'\b{re.escape(phrase)}\b', replacement, question_normalized)
    
    question = question_normalized
    target_docs = []
    q_lower = question.lower()
    # 1. Conduct Policy
    if any(k in q_lower for k in ["conduct", "ethics", "behaviour", "behavior", "conflict", "external activity", "external activities", "misconduct", "harassment", "bullying", "disciplinary", "whistleblower", "retaliation"]):
        target_docs.append("conduct_policy.txt")
    # 2. Finance Policy
    if any(k in q_lower for k in ["finance", "reimbursement", "expense", "meals", "claims", "invoice", "receipt", "audit"]):
        target_docs.append("finance_policy.txt")
    # 3. IT Security Policy
    if any(k in q_lower for k in ["security", "password", "encryption", "multi-factor", "mfa", "vpn", "firewall", "device", "assets", "phish", "phishing", "email"]) or re.search(r'\b(it|it security)\b', q_lower):
        target_docs.append("it_policy.pdf")
    # 4. Remote Work Agreement
    if any(k in q_lower for k in ["remote work agreement", "work from home", "wfh", "telecommut", "home office"]):
        target_docs.append("remote_work_agreement.pdf")
    elif "remote" in q_lower:
        # Remote work is covered in both Company Policy (hybrid) and Remote Work Agreement
        target_docs.extend(["company_policy.txt", "remote_work_agreement.pdf"])
    # 5. Company Policy
    if any(k in q_lower for k in ["company policy", "standard working hours", "work hours", "working hours", "leave", "holiday", "dress code", "provident fund", "probation", "casual leave", "sick leave", "earned leave"]):
        target_docs.append("company_policy.txt")
    # Fallback: if no target docs matched and "employee" or "company" is present, use company_policy.txt as fallback
    if not target_docs and any(k in q_lower for k in ["company", "employee"]):
        target_docs.append("company_policy.txt")

    intent = classify_intent(question)
    
    # 1. Normalization and cleaning
    clean_text = question.lower().replace("-", " ")
    clean_text = re.sub(r'[^\w\s]', ' ', clean_text)
    words = clean_text.split()
    
    # Extract numeric values from query words
    numeric_values = []
    for w in words:
        w_digits = re.sub(r'[^\d.]', '', w)
        if w_digits:
            try:
                numeric_values.append(float(w_digits))
            except ValueError:
                pass
                
    HELPER_WORDS = {
        'say', 'says', 'tell', 'tells', 'discuss', 'discusses', 'describe', 'describes',
        'mention', 'mentions', 'timeline', 'timelines', 'timel', 'timelin'
    }
    
    # Pre-compile stemmed representations of generic and helper words
    GENERIC_STEMS = set()
    for gw in list(val_config.GENERIC_WORDS) + list(HELPER_WORDS):
        gstems = clean_and_stem(gw)
        if gstems:
            GENERIC_STEMS.add(gstems[0])
            
    subjects = []
    qualifiers = []
    
    # 2. Extraction loop reusing clean_and_stem
    for w in words:
        # Prevent numeric values from becoming subjects/qualifiers
        w_digits = re.sub(r'[^\d]', '', w)
        if w_digits.isdigit():
            continue
            
        if w in val_config.GENERIC_WORDS or w in HELPER_WORDS:
            continue
            
        stems = clean_and_stem(w)
        if not stems:
            continue
        stem = stems[0]
        
        if stem in GENERIC_STEMS or stem in val_config.GENERIC_WORDS or stem in HELPER_WORDS:
            continue
            
        # TODO: Temporary static qualifier check. Will be replaced by a document-agnostic 
        # grammatical modifier extraction strategy in later phases.
        if w in val_config.QUALIFIER_KEYWORDS or stem in val_config.QUALIFIER_KEYWORDS:
            if stem not in qualifiers:
                qualifiers.append(stem)
        else:
            if stem not in subjects:
                subjects.append(stem)
                
    return ParsedQuery(
        intent=intent,
        subjects=subjects,
        qualifiers=qualifiers,
        raw_question=question,
        target_documents=target_docs,
        numeric_values=numeric_values
    )

@dataclass
class CGSResult:
    score: float
    s_emb: float
    s_ent: float
    s_attr: float
    s_const: float
    accepted: bool

def score_chunk(parsed_query: ParsedQuery, chunk: dict) -> CGSResult:
    # 1. Embedding Similarity Score
    dist = chunk.get("distance", 1.0)
    # Cosine distance ranges from 0 (perfect match) to 2 (perfect contradiction).
    # Normalize: similarity = 1 - d/2. Clamp to [0.0, 1.0].
    s_emb = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
    
    # Chunk text stemming
    chunk_text = chunk.get("text", "")
    chunk_stems_list = clean_and_stem(chunk_text)
    chunk_stems = set(chunk_stems_list)
    
    # Helper to check if a stemmed token is present in chunk
    def stem_matches_chunk(q_stem: str) -> bool:
        # Match using stems_match (exact or prefix <= 2 length difference)
        return any(stems_match(q_stem, c_stem) for c_stem in chunk_stems)
        
    # 2. Entity/Qualifier Match Score
    ent_active = len(parsed_query.qualifiers) > 0
    if not ent_active:
        s_ent = 0.0
    else:
        matched_ent = 0
        for q_qual in parsed_query.qualifiers:
            if stem_matches_chunk(q_qual):
                matched_ent += 1
        s_ent = matched_ent / len(parsed_query.qualifiers)
        
    # 3. Attribute/Subject Match Score
    attr_active = len(parsed_query.subjects) > 0
    if not attr_active:
        s_attr = 0.0
    else:
        matched_attr = 0
        for q_subj in parsed_query.subjects:
            if stem_matches_chunk(q_subj):
                matched_attr += 1
        s_attr = matched_attr / len(parsed_query.subjects)
        
    # 4. Constraint Match Score (Placeholder/Heuristic for Phase 3)
    const_active = False
    s_const = 0.0
    
    # Calculate weighted CGS with dynamic weight redistribution
    w_emb = val_config.CGS_WEIGHTS.get("emb", 0.30)
    w_rem = 1.0 - w_emb
    
    active_semantic_count = sum([ent_active, attr_active, const_active])
    
    if active_semantic_count == 0:
        w_emb = 1.0
        w_ent = 0.0
        w_attr = 0.0
        w_const = 0.0
    else:
        w_ent = (w_rem / active_semantic_count) if ent_active else 0.0
        w_attr = (w_rem / active_semantic_count) if attr_active else 0.0
        w_const = (w_rem / active_semantic_count) if const_active else 0.0
        
    cgs = (
        w_emb * s_emb +
        w_ent * s_ent +
        w_attr * s_attr +
        w_const * s_const
    )
    
    # Normalized frequency tie-breaker bonus for query subjects
    if attr_active and chunk_stems_list:
        matched_stems_count = 0
        for q_subj in parsed_query.subjects:
            if stem_matches_chunk(q_subj):
                occurrences = sum(1 for c_stem in chunk_stems_list if stems_match(q_subj, c_stem))
                matched_stems_count += occurrences
        frequency_bonus = min(0.08, 2.0 * (matched_stems_count / len(chunk_stems_list)))
        cgs += frequency_bonus
        
    # Soft document-aware preference boost
    if hasattr(parsed_query, "target_documents") and parsed_query.target_documents:
        meta = chunk.get('metadata') or {}
        source = meta.get('source') or chunk.get('source')
        if source in parsed_query.target_documents:
            cgs += 0.15
            
    accepted = cgs >= val_config.CGS_THRESHOLD
    
    return CGSResult(
        score=cgs,
        s_emb=s_emb,
        s_ent=s_ent if ent_active else 1.0,
        s_attr=s_attr if attr_active else 1.0,
        s_const=s_const if const_active else 1.0,
        accepted=accepted
    )

class ValidationState(Enum):
    SUPPORTED = auto()
    CONTRADICTED = auto()
    AMBIGUOUS = auto()
    NOT_FOUND = auto()

@dataclass
class Constraint:
    entity: List[str]               # Subject entity stems
    attribute: List[str]            # Attribute/dimension stems
    operator: str                   # '<=', '<', '>=', '>', '==', 'RANGE'
    value: Optional[float] = None
    range_min: Optional[float] = None
    range_max: Optional[float] = None
    unit: Optional[str] = None      # Unit of measurement
    source_text: str = ""

@dataclass
class Target:
    entity: List[str]               # Target entity stems
    attribute: List[str]            # Target attribute stems
    value: Optional[float] = None
    unit: Optional[str] = None      # Target unit (if present)

@dataclass
class ValidationResult:
    state: ValidationState
    confidence: float
    matched_constraint: Optional[Constraint] = None
    reason: str = ""

def clean_and_stem(text: str) -> List[str]:
    if not text:
        return []
    # Replace hyphens with spaces to split "part-time" -> "part time"
    text = text.lower().replace("-", " ")
    text = re.sub(r'[^\w\s]', ' ', text)
    words = text.split()
    stems = []
    
    stop_words = val_config.STOP_WORDS
    
    for w in words:
        if w in stop_words:
            continue
        stem = w
        # Handle adverb suffix (only for words longer than 7 characters, e.g. remotely but not monthly)
        if stem.endswith('ly') and len(stem) > 7:
            stem = stem[:-2]
            
        # Handle plurals
        if stem.endswith('ies'):
            stem = stem[:-3] + 'y'
        elif stem.endswith('es') and not stem.endswith('ees'):
            stem = stem[:-2]
        elif stem.endswith('s') and not stem.endswith('ss') and not stem.endswith('us') and not stem.endswith('is') and not stem.endswith('os'):
            stem = stem[:-1]
                
        # Handle verbal suffixes
        if stem.endswith('ing'):
            stem = stem[:-3]
        elif stem.endswith('ed'):
            stem = stem[:-2]
            
        # Strip trailing 'ment' (e.g. equipment -> equip, reimbursement -> reimburs)
        if stem.endswith('ment') and len(stem) > 6:
            stem = stem[:-4]
            
        # Strip trailing 'e' for words longer than or equal to 4 characters
        if stem.endswith('e') and len(stem) >= 4:
            stem = stem[:-1]
            
        if len(stem) >= 3 or stem.isdigit():
            local_syns = {'discount': 'reduc', 'worth': 'valu'}
            if stem in local_syns:
                stem = local_syns[stem]
            stems.append(stem)
    return stems

def get_canonical_token(token: str) -> str:
    """
    Maps a token or stem to its canonical representation using SYNONYM_MAP and ANTONYM_MAP from config.
    """
    t = token.lower().strip()
    # 1. Resolve synonyms
    if t in val_config.SYNONYM_MAP:
        t = val_config.SYNONYM_MAP[t]
    # 2. Resolve antonyms (for grounding compatibility)
    if t in val_config.ANTONYM_MAP:
        t = val_config.ANTONYM_MAP[t]
    return t

def stems_match(s1: str, s2: str) -> bool:
    c1 = get_canonical_token(s1)
    c2 = get_canonical_token(s2)
    if c1 == c2:
        return True
    # Allow prefix matches with at most 2 characters difference only if the stem is at least 5 characters long
    if len(c1) >= 5 and c2.startswith(c1) and len(c2) - len(c1) <= 2:
        return True
    if len(c2) >= 5 and c1.startswith(c2) and len(c1) - len(c2) <= 2:
        return True
    return False

def validate_grounding(parsed_query: ParsedQuery, chunks: List[dict]) -> bool:
    if not chunks:
        return False
        
    combined_chunks_text = " ".join([c.get("text", "") for c in chunks])
    chunk_stems = set(clean_and_stem(combined_chunks_text))
    
    missing_stems = []
    required_stems = [
        q for q in (parsed_query.subjects + parsed_query.qualifiers)
        if not (q.isdigit() or any(c.isdigit() for c in q))
    ]
    
    for q_stem in required_stems:
        # Match using stems_match (exact, prefix <= 2, or canonical synonym/antonym mappings)
        if any(stems_match(q_stem, c_stem) for c_stem in chunk_stems):
            continue
            
        missing_stems.append(q_stem)
        
    if missing_stems:
        print(f"[Layer2] Grounding Validator rejected query. Missing entities: {missing_stems}")
        return False
    return True

def extract_entity_tokens(text: str) -> List[str]:
    return clean_and_stem(text)

def extract_attribute_tokens(text: str, entity_tokens: Optional[List[str]] = None) -> List[str]:
    tokens = clean_and_stem(text)
    
    # Filter out entity tokens if provided
    if entity_tokens:
        entity_set = set(entity_tokens)
        tokens = [t for t in tokens if t not in entity_set]
        
    # General metric/currency units to exclude (stemmed values)
    exclude_units = {'gb', 'mb', 'kb', 'usd', 'kg', 'usd', 'eur', 'cent', 'amp', 'volt'}
    
    # General boundary/meta/action words to exclude from attributes (stemmed values)
    exclude_meta = {
        'limit', 'allowanc', 'allowance', 'count', 'frequenci', 'frequency', 
        'valu', 'value', 'worth', 'maximum', 'minimum', 'max', 'min', 'cap', 'exce', 'exceed',
        'requir', 'require', 'receiv', 'receive', 'accept', 'least'
    }
    
    filtered_tokens = []
    for t in tokens:
        if t in exclude_units or t in exclude_meta:
            continue
        filtered_tokens.append(t)
        
    return filtered_tokens

def parse_date_to_ordinal(month_str: str, day_str: str) -> float:
    months = {
        'jan': 0, 'feb': 31, 'mar': 59, 'apr': 90, 'may': 120, 'jun': 151,
        'jul': 181, 'aug': 212, 'sep': 243, 'oct': 273, 'nov': 304, 'dec': 334
    }
    m = month_str.lower()[:3]
    base = months.get(m, 0)
    day = int(day_str)
    return float(base + day)

def parse_time_to_minutes(time_str: str, period_str: str) -> float:
    hour = int(time_str)
    period = period_str.lower()
    if period == "pm" and hour != 12:
        hour += 12
    elif period == "am" and hour == 12:
        hour = 0
    return float(hour * 60)

def parse_unit(text: str) -> Optional[str]:
    lower_text = text.lower()
    if "$" in lower_text or "usd" in lower_text or "dollar" in lower_text:
        return "usd"
    for u in ["days per week", "days/week", "characters", "chars", "years", "days", "weeks", "months", "gb", "mb", "percent", "%"]:
        if u in ["gb", "mb"]:
            if re.search(r'\b' + re.escape(u) + r'\b', lower_text):
                return u
        elif u in lower_text:
            if u in ["days/week", "days per week"]:
                return "days/week"
            if u == "chars":
                return "characters"
            if u == "%":
                return "percent"
            return u
    return None

def extract_constraints(text: str) -> List[Constraint]:
    if not text:
        return []
        
    # Skip constraint extraction for illustrative examples
    lower_text = text.lower()
    if "suppose" in lower_text or "practical example" in lower_text or "hypothetical scenario" in lower_text:
        return []
        
    sentences = [s.strip() for s in re.split(r'[.;!?\n]\s*', text) if s.strip()]
    all_constraints = []
    for sent in sentences:
        if len(sent.split()) < 3:
            continue
        all_constraints.extend(extract_single_sentence_constraint(sent))
    return all_constraints

def extract_single_sentence_constraint(text: str) -> List[Constraint]:
    constraints = []
    
    # Known Entity Patterns
    KNOWN_ENTITIES = [
        "remote workers", "remote worker",
        "premium users", "premium user",
        "basic users", "basic user",
        "full time employees", "full time employee", "full-time employees", "full-time employee",
        "part time employees", "part time employee", "part-time employees", "part-time employee",
        "applicants", "applicant",
        "contractors", "contractor",
        "consultants", "consultant",
        "freelancers", "freelancer",
        "executives", "executive",
        "vice presidents", "vice president",
        "directors", "director"
    ]
    
    lower_text = text.lower()
    
    # Strip section headers/prefixes like "section 1:", "section 3.", "part 2:"
    lower_text = re.sub(r'\b(section|part|phase|step)\s+\d+[\s:\.\-]*', '', lower_text)
    
    # Normalize spelled out words to digits
    word_to_digit = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
        'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'
    }
    for w, d in word_to_digit.items():
        lower_text = re.sub(r'\b' + w + r'\b', d, lower_text)
        
    matched_entity_str = ""
    for ke in KNOWN_ENTITIES:
        ke_pat = r'\b' + re.escape(ke).replace(r'\-', r'[\-\s]') + r'\b'
        if re.search(ke_pat, lower_text):
            matched_entity_str = ke
            break
            
    entity_stems = clean_and_stem(matched_entity_str) if matched_entity_str else []
    
    # Parse unit
    unit = parse_unit(lower_text)
    
    # Determine default operator based on prefix markers
    op = "=="
    if re.search(r'\b(at least|minimum|min|>=|above|over|more than|older than|no less than)\b', lower_text):
        op = ">="
    elif re.search(r'\b(under|below|<|less than|fewer than|maximum|max|at most|no more than|up to|limit|cap)\b', lower_text):
        op = "<="
    elif re.search(r'\b(every|each|exactly|is|must be)\s*\d+', lower_text):
        op = "=="
        
    # --- 1. Date Range Check ---
    date_range_pat = r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*(\d{1,2})(?:st|nd|rd|th)?\s*(?:to|and|-)\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*(\d{1,2})(?:st|nd|rd|th)?\b'
    date_match = re.search(date_range_pat, lower_text)
    if date_match:
        val_min = parse_date_to_ordinal(date_match.group(1), date_match.group(2))
        val_max = parse_date_to_ordinal(date_match.group(3), date_match.group(4))
        clean_text_for_attr = lower_text.replace(date_match.group(0), "")
        attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
        constraints.append(Constraint(
            entity=entity_stems,
            attribute=attr_stems,
            operator="RANGE",
            range_min=val_min,
            range_max=val_max,
            unit="days" if not unit else unit,
            source_text=text
        ))
        return constraints

    # --- 2. Time Range Check ---
    time_range_pat = r'\b(\d{1,2})(?::\d{2})?\s*(am|pm)\s*(?:to|and|-)\s*(\d{1,2})(?::\d{2})?\s*(am|pm)\b'
    time_match = re.search(time_range_pat, lower_text)
    if time_match:
        val_min = parse_time_to_minutes(time_match.group(1), time_match.group(2))
        val_max = parse_time_to_minutes(time_match.group(3), time_match.group(4))
        clean_text_for_attr = lower_text.replace(time_match.group(0), "")
        attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
        constraints.append(Constraint(
            entity=entity_stems,
            attribute=attr_stems,
            operator="RANGE",
            range_min=val_min,
            range_max=val_max,
            unit="minutes" if not unit else unit,
            source_text=text
        ))
        return constraints

    # --- 3. Monetary Value Check ---
    monetary_pat = r'[\$\u20b9]\s*(\d+(?:,\d+)*(?:\.\d+)?)'
    mon_matches = list(re.finditer(monetary_pat, lower_text))
    if mon_matches:
        for m in mon_matches:
            val = float(m.group(1).replace(',', ''))
            clean_text_for_attr = lower_text.replace(m.group(0), "")
            attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
            mon_op = op if op in [">=", "<=", ">", "<"] else "<="
            constraints.append(Constraint(
                entity=entity_stems,
                attribute=attr_stems,
                operator=mon_op,
                value=val,
                unit="usd" if not unit else unit,
                source_text=text
            ))
        return constraints

    # --- 4. Percentage Check ---
    percentage_pat = r'(\d+(?:\.\d+)?)\s*%'
    pct_match = re.search(percentage_pat, lower_text)
    if pct_match:
        val = float(pct_match.group(1))
        clean_text_for_attr = lower_text.replace(pct_match.group(0), "")
        attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
        constraints.append(Constraint(
            entity=entity_stems,
            attribute=attr_stems,
            operator=op,
            value=val,
            unit="percent" if not unit else unit,
            source_text=text
        ))
        return constraints

    # --- 5.a Age Range Check ---
    age_range_pat = r'\b(?:age|aged)\s+(\d+)\s*(?:to|and|-)\s*(\d+)\b'
    age_range_match = re.search(age_range_pat, lower_text)
    if age_range_match:
        val_min = float(age_range_match.group(1))
        val_max = float(age_range_match.group(2))
        clean_text_for_attr = lower_text.replace(age_range_match.group(0), "")
        attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
        attr_stems.extend(['age', 'year', 'old'])
        constraints.append(Constraint(
            entity=entity_stems,
            attribute=attr_stems,
            operator="RANGE",
            range_min=val_min,
            range_max=val_max,
            unit="years" if not unit else unit,
            source_text=text
        ))
        return constraints

    # --- 5. Age Limit Check ---
    age_pat = r'\b(\d+)\s*(?:years?\s*old|age)\b'
    age_match = re.search(age_pat, lower_text)
    if age_match:
        val = float(age_match.group(1))
        clean_text_for_attr = lower_text.replace(age_match.group(0), "")
        attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
        constraints.append(Constraint(
            entity=entity_stems,
            attribute=attr_stems,
            operator=op,
            value=val,
            unit="years" if not unit else unit,
            source_text=text
        ))
        return constraints

    # --- 6. Generic Numeric Limit Check ---
    numeric_pat = r'\b(\d+(?:,\d+)*(?:\.\d+)?)\b'
    num_matches = list(re.finditer(numeric_pat, lower_text))
    if num_matches:
        for m in num_matches:
            val = float(m.group(1).replace(',', ''))
            clean_text_for_attr = lower_text.replace(m.group(0), "")
            attr_stems = extract_attribute_tokens(clean_text_for_attr, entity_stems)
            constraints.append(Constraint(
                entity=entity_stems,
                attribute=attr_stems,
                operator=op,
                value=val,
                unit=unit,
                source_text=text
            ))
            return constraints

    # --- 7. Boolean Constraint Check ---
    is_boolean = False
    boolean_val = None
    if re.search(r'\b(prohibit[a-z]*|forbidden|not\s+allowed|deni[a-z]*|violat[a-z]*|must\s+not|against\s+policy)\b', lower_text):
        is_boolean = True
        boolean_val = False
    elif re.search(r'\b(allow[a-z]*|permit[a-z]*|authoriz[a-z]*|must|requir[a-z]*|eligib[a-z]*|entitl[a-z]*)\b', lower_text):
        is_boolean = True
        boolean_val = True
        
    if is_boolean:
        attr_stems = extract_attribute_tokens(lower_text, entity_stems)
        action_verbs = {'allow', 'permit', 'authoriz', 'must', 'requir', 'prohibit', 'forbidden', 'deni', 'violat'}
        attr_stems = [a for a in attr_stems if a not in action_verbs]
        constraints.append(Constraint(
            entity=entity_stems,
            attribute=attr_stems,
            operator="==",
            value=boolean_val,
            unit=None,
            source_text=text
        ))
        return constraints

    return []

def extract_query_target(pq: ParsedQuery) -> Optional[Target]:
    text = pq.raw_question.lower()
    
    # Normalize spelled out words to digits
    word_to_digit = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
        'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'
    }
    for w, d in word_to_digit.items():
        text = re.sub(r'\b' + w + r'\b', d, text)
    
    # 1. Age Target
    age_match = re.search(r'\b(\d+)\s*(?:years?\s*old|age|aged)\b', text)
    if age_match:
        val = float(age_match.group(1))
        return Target(entity=pq.subjects, attribute=['age', 'year', 'old'], value=val, unit='years')
        
    # 2. Monetary Target
    mon_match = re.search(r'[\$\u20b9]\s*(\d+(?:,\d+)*(?:\.\d+)?)', text)
    if mon_match:
        val = float(mon_match.group(1).replace(',', ''))
        attr = pq.qualifiers + ['claim', 'reimburs', 'expens', 'receipt']
        if 'no receipt' in text or 'without receipt' in text or 'no  receipt' in text:
            attr.append('no_receipt')
        return Target(entity=pq.subjects, attribute=attr, value=val, unit='usd')
        
    # 3. Numeric + Unit Target (e.g. 12-character, 4 days, 16 characters)
    num_unit_match = re.search(r'\b(\d+)\s*(?:[a-zA-Z]+\s*){0,2}(characters?|chars?|days?|weeks?|gb|mb|kb|years?|passwords?)\b', text)
    if num_unit_match:
        val = float(num_unit_match.group(1))
        unit = num_unit_match.group(2)
        attr = pq.qualifiers + [unit]
        if 'character' in unit or 'char' in unit:
            attr.extend(['charact', 'long', 'length'])
        return Target(entity=pq.subjects, attribute=attr, value=val, unit=unit)
        
    # 4. Generic Numeric Target
    num_match = re.search(r'\b(\d+(?:,\d+)*(?:\.\d+)?)\b', text)
    if num_match:
        val = float(num_match.group(1).replace(',', ''))
        return Target(entity=pq.subjects, attribute=pq.qualifiers, value=val, unit=None)
        
    # 5. Boolean target
    return Target(entity=pq.subjects, attribute=pq.qualifiers, value=None, unit=None)

def evaluate_constraint(target: Target, constraints: List[Constraint]) -> ValidationResult:
    if not constraints:
        return ValidationResult(state=ValidationState.NOT_FOUND, confidence=0.0, reason="No constraints found in context")
        
    matched_constraints = []
    for c in constraints:
        # Match entity
        ent_match = False
        if not target.entity:
            ent_match = True
        else:
            ent_match = any(stems_match(te, ce) for te in target.entity for ce in (c.entity + c.attribute))
            
        # Match attribute
        attr_match = False
        if not target.attribute:
            attr_match = True
        elif target.unit == "usd" and c.unit == "usd" and ent_match:
            attr_match = True
        else:
            attr_match = any(stems_match(ta, ca) for ta in target.attribute for ca in (c.attribute + c.entity))
            
        # Match unit if present
        unit_match = True
        if target.unit == "usd" or c.unit == "usd":
            unit_match = (target.unit == c.unit)
        elif target.unit and c.unit:
            unit_match = (target.unit in c.unit or c.unit in target.unit)
            
        if ent_match and attr_match and unit_match:
            matched_constraints.append(c)
            
    if not matched_constraints:
        return ValidationResult(state=ValidationState.NOT_FOUND, confidence=0.0, reason="No matching constraint for entity/attribute/unit")
        
    # Evaluate matched constraints
    contradicted = []
    supported = []
    ambiguous = []
    
    for c in matched_constraints:
        # Special check for receipt/invoice requirements
        is_receipt_query = any(w in target.attribute for w in ['receipt', 'invoic'])
        is_receipt_constraint = any(w in c.attribute for w in ['receipt', 'invoic', 'transact'])
        
        if is_receipt_query and is_receipt_constraint:
            threshold = c.value if c.value is not None else 25.0
            val_t = target.value if target.value is not None else 0.0
            requires_receipt = (val_t > threshold)
            
            asks_no_receipt = 'no_receipt' in target.attribute
            if asks_no_receipt:
                if requires_receipt:
                    contradicted.append((c, f"Transaction {val_t} > {threshold} requires a receipt"))
                else:
                    supported.append(c)
            else:
                supported.append(c)
            continue

        # If target has no numeric value, check for boolean contradictions (allowed vs prohibited)
        if target.value is None:
            lower_source = c.source_text.lower()
            is_prohibited = any(w in lower_source for w in ["prohibit", "forbidden", "not allowed", "no ", "violation", "restrict"])
            if is_prohibited:
                # If target subject matches prohibited constraint, it is contradicted
                contradicted.append((c, "Boolean contradiction (prohibited in context)"))
            else:
                supported.append(c)
            continue
            
        # Compare numeric values
        val_t = target.value
        
        # If target value is numeric, but constraint value is boolean, skip
        if isinstance(val_t, (int, float)) and not isinstance(val_t, bool) and isinstance(c.value, bool):
            continue
        
        if c.operator == "RANGE":
            if c.range_min is not None and c.range_max is not None:
                if c.range_min <= val_t <= c.range_max:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} out of range [{c.range_min}, {c.range_max}]"))
            else:
                ambiguous.append((c, "Range boundaries undefined"))
        else:
            val_c = c.value
            if val_c is None:
                if isinstance(c.value, bool):
                    # Boolean constraint mismatch
                    if val_t != c.value:
                        contradicted.append((c, "Boolean constraint contradiction"))
                    else:
                        supported.append(c)
                else:
                    ambiguous.append((c, "Constraint value undefined"))
                continue
                
            op = c.operator
            if op == "==":
                if val_t == val_c:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} != {val_c}"))
            elif op == "!=":
                if val_t != val_c:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} == {val_c} (should be !=)"))
            elif op == "<":
                if val_t < val_c:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} is not < {val_c}"))
            elif op == "<=":
                if val_t <= val_c:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} is not <= {val_c}"))
            elif op == ">":
                if val_t > val_c:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} is not > {val_c}"))
            elif op == ">=":
                if val_t >= val_c:
                    supported.append(c)
                else:
                    contradicted.append((c, f"Value {val_t} is not >= {val_c}"))
            else:
                ambiguous.append((c, f"Unknown operator {op}"))
                
    def get_overlap_score(c: Constraint, target_attrs: List[str], target_subjects: List[str]) -> int:
        c_attrs = set(c.attribute + c.entity)
        score = 0
        for ta in set(target_attrs):
            if ta in ['claim', 'reimburs', 'expens']:
                continue
            if any(stems_match(ta, ca) for ca in c_attrs):
                score += 1
        for ts in set(target_subjects):
            if any(stems_match(ts, ca) for ca in c_attrs):
                score += 5
        return score

    def get_sort_key(item):
        c = item[0] if isinstance(item, tuple) else item
        overlap = get_overlap_score(c, target.attribute, target.entity)
        diff = float('inf')
        if c.value is not None and target.value is not None:
            try:
                diff = abs(float(c.value) - float(target.value))
            except Exception:
                pass
        return (-overlap, diff)

    if contradicted:
        contradicted.sort(key=get_sort_key)
        c, reason = contradicted[0]
        return ValidationResult(state=ValidationState.CONTRADICTED, confidence=1.0, matched_constraint=c, reason=reason)
    elif supported:
        supported.sort(key=get_sort_key)
        return ValidationResult(state=ValidationState.SUPPORTED, confidence=1.0, matched_constraint=supported[0], reason="Value satisfies constraint conditions")
    elif ambiguous:
        c, reason = ambiguous[0]
        return ValidationResult(state=ValidationState.AMBIGUOUS, confidence=0.5, matched_constraint=c, reason=reason)
    else:
        return ValidationResult(state=ValidationState.NOT_FOUND, confidence=0.0, reason="No evaluable constraints matched")
