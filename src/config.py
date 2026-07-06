from dataclasses import dataclass, field
from typing import Dict, Set

@dataclass
class ValidationConfig:
    # Retriever & Context filtering limits
    EMBEDDING_DISTANCE_LIMIT: float = 1.10
    ADAPTIVE_DISTANCE_CEILING: float = 1.80
    MIN_CHUNK_CHAR_LEN: int = 50
    MIN_CHUNK_WORD_LEN: int = 10
    
    # Adaptive retrieval parameters
    ADAPTIVE_TOP_K: Dict[str, int] = field(default_factory=lambda: {
        "COMPARISON": 15,
        "SUMMARY": 10,
        "PROCEDURE": 8,
        "STANDARD": 8
    })
    
    # Chunk Grounding Score (CGS)
    CGS_THRESHOLD: float = 0.50
    CGS_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "emb": 0.30,
        "ent": 0.35,
        "attr": 0.35,
        "const": 0.00
    })
    
    # Layer 3 response validation
    RESPONSE_VALIDATION_THRESHOLD: float = 0.50  # Minimum ratio of ENTAILED claims
    L3_PREFIXES_TO_STRIP: Set[str] = field(default_factory=lambda: {
        "Answer:", "Response:", "Assistant:", "Grounded Answer:"
    })

    # Query Rewriter Configuration (v2.0)
    ENABLE_QUERY_REWRITER: bool = True
    QUERY_REWRITER_MODEL: str = "phi3"
    QUERY_REWRITER_TIMEOUT: float = 10.0
    QUERY_REWRITER_DISTANCE_THRESHOLD: float = 0.65
    QUERY_REWRITER_CGS_THRESHOLD: float = 0.60
    CONTEXT_AWARE_METADATA: bool = True

    # Preprocessing vocabularies
    QUALIFIER_KEYWORDS: Set[str] = field(default_factory=lambda: {
        'full', 'part', 'time', 'remote', 'remot', 'premium', 'basic'
    })
    QUALIFIER_WORDS: Set[str] = field(default_factory=lambda: {
        'full', 'part', 'time', 'remote', 'remot', 'premium', 'basic'
    })
    
    GENERIC_WORDS: Set[str] = field(default_factory=lambda: {
        'rules', 'rule', 'policy', 'policies', 'requirements', 'requirement', 
        'details', 'detail', 'information', 'guideline', 'guidelines', 
        'explain', 'describe', 'tell', 'give', 'show', 'list', 'outline', 
        'summarize', 'question', 'answer', 'ask', 'what', 'where', 'who', 
        'why', 'how', 'many', 'much', 'can', 'could', 'is', 'are', 'do', 
        'does', 'did', 'should', 'would', 'will', 'allow', 'permit', 
        'eligible', 'entitled', 'about', 'on', 'in', 'of', 'to', 'for', 
        'with', 'by', 'at', 'an', 'a', 'the', 'and', 'or',
        'limit', 'allowance', 'allowanc', 'cap', 'business', 'busines', 'busi', 'travel', 'handle', 'handling', 'handl', 'manage', 'respond', 'time', 'day', 'days', 'daily', 'year', 'years', 'operating', 'system', 'systems',
        'often', 'penalty', 'penalties', 'violation', 'violations', 'allowed', 'prohibited',
        'long', 'there', 'ther', 'per', 'option', 'options', 'optional', 'happen', 'happens', 'happened', 'claim', 'old',
        'query', 'prompt', 'input', 'text',
        'compare', 'comparison', 'difference', 'different', 'versus', 'vs', 'agreement', 'discrepancy', 'contrasting', 'similarities', 'similarity', 'similar',
        'require', 'requires', 'across', 'through', 'between', 'under', 'over', 'after', 'before', 'above', 'below',
        'highlight', 'highlighting', 'major', 'combine', 'combining', 'combin', 'discuss', 'discusses', 'discussing', 
        'mention', 'mentions', 'mentioning', 'together', 'document', 'documents', 'docu', 'docs', 'doc',
        'category', 'categories', 'categor',
        'mandatory', 'required', 'specify', 'specified', 'specifies', 'specifying', 'specifi',
        'follow', 'following', 'accord', 'according', 'accordance', 'issu', 'issued', 'issuing', 'other', 'acceptabl', 'acceptable', 'suspect', 'suspected', 'suspecting', 'suspicious',
        'contact', 'regard', 'regarding', 'regards', 'expectation', 'expectations', 'key', 'observe', 'observing', 'observed', 'observ', 'view', 'viewing', 'show', 'showing', 'explain', 'explaining', 'explained',
        'company', 'compani', 'employee', 'employe', 'solutions', 'solution', 'novatech'
    })

    STOP_WORDS: Set[str] = field(default_factory=lambda: {
        'what', 'is', 'the', 'are', 'can', 'do', 'how', 'many', 'of', 'to', 'in', 
        'on', 'a', 'an', 'for', 'does', 'by', 'with', 'from', 'about', 'this', 
        'that', 'these', 'those', 'any', 'all', 'some', 'be', 'been', 'being', 
        'have', 'has', 'had', 'did', 'get', 'receive', 'should', 
        'would', 'could', 'must', 'need', 'give', 'take', 'who', 'where', 'when', 
        'why', 'which', 'their', 'them', 'they', 'our', 'us', 'we', 'you', 'your', 
        'i', 'my', 'me', 'he', 'she', 'him', 'her', 'under', 'above', 'below', 
        'over', 'between', 'before', 'after', 'during', 'were', 'was', 'much', 
        'finish', 'complete', 'provide', 'provided', 'run', 'use', 'using', 
        'used', 'make', 'made', 'go', 'come', 'taken'
    })

    # Synonym map containing mapping from stemmed/raw query token to canonical stem token (all keys and values stemmed)
    SYNONYM_MAP: Dict[str, str] = field(default_factory=lambda: {
        'discover': 'receiv',
        'los': 'lost',
        'bully': 'harass',
        'bullying': 'harass',
        'length': 'long',
        'conduct': 'behaviour',
        'behavior': 'behaviour',  # handle spelling variations
        'unethical': 'behaviour',
        'unethic': 'behaviour',
        'violat': 'disciplin',
        'violation': 'disciplin',
        'violations': 'disciplin',
        'disciplinary': 'disciplin',
        'disciplinari': 'disciplin',
        'discipline': 'disciplin',
        'disciplin': 'disciplin',
        'guidelin': 'policy',
        'guideline': 'policy',
        'guidelines': 'policy',
        'polici': 'policy',
        'updat': 'chang',
        'update': 'chang',
        'change': 'chang',
        'chang': 'chang',
        'bonu': 'incent',
        'bonus': 'incent',
        'incent': 'incent',
        'incentive': 'incent',
        'requir': 'policy',
        'requirement': 'policy',
        'requirements': 'policy',
        'reimburs': 'expense',
        'reimbursement': 'expense',
        'expense': 'expense',
        'transaction': 'expense',
        'transactions': 'expense',
        'transact': 'expense',
        'durat': 'day',
        'duration': 'day',
        'day': 'day',
        'days': 'day',
        'amount': 'valu',
        'value': 'valu',
        'valu': 'valu',
        'cost': 'price',
        'price': 'cost',
        'discount': 'reduc',
        'reduc': 'reduc',
        'worth': 'valu',
        'staff': 'employe',
        'worker': 'employe',
        'member': 'employe',
        'personnel': 'employe',
        'employee': 'employe',
        'employe': 'employe',
        'food': 'meal',
        'full': 'employe',
        'renter': 'renter',
        'tenant': 'renter',
        'lessee': 'renter',
        'lesse': 'renter',
        'landlord': 'owner',
        'lessor': 'owner',
        'owner': 'owner',
        'candidate': 'student',
        'candidat': 'student',
        'scholar': 'student',
        'student': 'student',
        'doctor': 'physician',
        'cardiologist': 'physician',
        'surgeon': 'physician',
        'physician': 'physician',
        'trial': 'studi',
        'experiment': 'studi',
        'study': 'studi',
        'studi': 'studi',
        'mac': 'macos',
        'macintosh': 'macos',
        'osx': 'macos',
        'app': 'applic',
        'application': 'applic',
        'applic': 'applic',
        'program': 'applic',
        'software': 'applic',
        'softwar': 'applic',
        'leak': 'burst',
        'rupture': 'burst',
        'ruptur': 'burst',
        'burst': 'burst',
        'benefit': 'insuranc',
        'benefits': 'insuranc',
        'insurance': 'insuranc',
        'insuranc': 'insuranc',
        'consultant': 'contractor',
        'vendor': 'contractor',
        'contractor': 'contractor',
        'resolved': 'settl',
        'resolv': 'settl',
        'disputed': 'settl',
        'disput': 'settl',
        'settled': 'settl',
        'settle': 'settl',
        'settl': 'settl',
        'mature': 'adult',
        'matur': 'adult',
        'grown': 'adult',
        'adult': 'adult',
        'doctoral': 'phd',
        'phd': 'phd',
        'tier': 'licens',
        'level': 'licens',
        'edition': 'licens',
        'license': 'licens',
        'licens': 'licens',
        'property': 'owner'
    })

    # Antonym map containing opposite logic mapping (all keys and values stemmed)
    ANTONYM_MAP: Dict[str, str] = field(default_factory=lambda: {
        'allow': 'prohibit',
        'prohibit': 'allow',
        'permit': 'prohibit',
        'prohibiting': 'allow',
        'allowed': 'prohibit',
        'prohibited': 'allow',
        'required': 'option',
        'optional': 'requir',
        'requir': 'option',
        'option': 'requir',
        'enabled': 'disabl',
        'disabled': 'enabl',
        'enabl': 'disabl',
        'disabl': 'enabl',
        'approved': 'reject',
        'rejected': 'approv',
        'approv': 'reject',
        'reject': 'approv',
        'present': 'absent',
        'absent': 'present'
    })

# Global configuration instance
config = ValidationConfig()
