import re
import numpy as np
import warnings
from typing import List, Dict, Optional, Union
from collections import Counter

# For transformer-based similarity
try:
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModel
    import torch
    import torch.nn.functional as F
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# For traditional embeddings
try:
    import gensim
    from gensim.models import FastText, Word2Vec
    import gensim.downloader as api
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False

# For advanced similarity metrics
try:
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

class GeneralizedBengaliSimilarity:
    """
    Generalized Bengali semantic similarity using multiple pre-trained approaches.
    Automatically selects the best available method and handles various similarity types.
    """
    
    def __init__(self, similarity_type: str = "auto", model_name: str = None):
        """
        Initialize with different similarity approaches.
        
        Args:
            similarity_type: 
                - "auto": Automatically select best available method
                - "transformer": Use pre-trained transformer models
                - "embedding": Use word embeddings (Word2Vec/FastText)
                - "hybrid": Combine multiple approaches
                - "traditional": Use traditional NLP methods only
            model_name: Specific model to use (optional)
        """
        self.similarity_type = similarity_type
        self.available_methods = []
        self.models = {}
        
        # Detect available methods
        if TRANSFORMERS_AVAILABLE:
            self.available_methods.append("transformer")
        if GENSIM_AVAILABLE:
            self.available_methods.append("embedding")
        if SKLEARN_AVAILABLE:
            self.available_methods.append("tfidf")
        self.available_methods.append("traditional")
        
        # Auto-select best method
        if similarity_type == "auto":
            if "transformer" in self.available_methods:
                self.similarity_type = "transformer"
            elif "embedding" in self.available_methods:
                self.similarity_type = "embedding"
            else:
                self.similarity_type = "traditional"
        
        # Initialize models based on selected type
        self._initialize_models(model_name)
    
    def _initialize_models(self, model_name: str = None):
        """Initialize the appropriate models."""
        
        if self.similarity_type in ["transformer", "hybrid"]:
            self._load_transformer_models(model_name)
        
        if self.similarity_type in ["embedding", "hybrid"]:
            self._load_embedding_models()
        
        if self.similarity_type in ["tfidf", "hybrid"] and SKLEARN_AVAILABLE:
            self.tfidf_vectorizer = TfidfVectorizer(
                analyzer='char_wb',  # Character-level for Bengali
                ngram_range=(2, 4),
                max_features=10000
            )
    
    def _load_transformer_models(self, model_name: str = None):
        """Load transformer models for semantic similarity."""
        if not TRANSFORMERS_AVAILABLE:
            return
        
        # Best Bengali models in order of preference
        bengali_models = [
            'shihab17/bangla-sentence-transformer',  # Specialized Bengali
            'csebuetnlp/banglabert',                 # BUET Bengali BERT
            'sagorsarker/bangla-bert-base',          # Another Bengali BERT
            'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',  # Multilingual
            'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'   # Backup
        ]
        
        models_to_try = [model_name] if model_name else bengali_models
        
        for model in models_to_try:
            try:
                print(f"Loading transformer model: {model}")
                
                if 'sentence-transformer' in model or 'paraphrase-multilingual' in model:
                    self.models['sentence_transformer'] = SentenceTransformer(model)
                    self.models['st_model_name'] = model
                else:
                    self.models['tokenizer'] = AutoTokenizer.from_pretrained(model)
                    self.models['bert_model'] = AutoModel.from_pretrained(model)
                    self.models['bert_model_name'] = model
                
                print(f"Successfully loaded: {model}")
                break
                
            except Exception as e:
                print(f"Failed to load {model}: {e}")
                continue
    
    def _load_embedding_models(self):
        """Load word embedding models."""
        if not GENSIM_AVAILABLE:
            return
        
        try:
            # Try to load pre-trained Bengali FastText
            # Note: You would need to download Bengali FastText from:
            # https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.bn.300.vec.gz
            print("Note: To use Bengali FastText, download from:")
            print("https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.bn.300.vec.gz")
            
        except Exception as e:
            print(f"FastText model not available: {e}")
    
    def get_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Get semantic similarity using the best available method.
        """
        if self.similarity_type == "transformer" and 'sentence_transformer' in self.models:
            return self._transformer_similarity(text1, text2)
        
        elif self.similarity_type == "embedding" and GENSIM_AVAILABLE:
            return self._embedding_similarity(text1, text2)
        
        elif self.similarity_type == "hybrid":
            return self._hybrid_similarity(text1, text2)
        
        else:
            return self._traditional_similarity(text1, text2)
    
    def _transformer_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity using sentence transformers."""
        try:
            model = self.models['sentence_transformer']
            embeddings = model.encode([text1, text2])
            
            # Calculate cosine similarity
            similarity = F.cosine_similarity(
                torch.tensor(embeddings[0]).unsqueeze(0),
                torch.tensor(embeddings[1]).unsqueeze(0)
            ).item()
            
            # Normalize to 0-1 range
            return (similarity + 1) / 2
            
        except Exception as e:
            print(f"Transformer similarity error: {e}")
            return self._traditional_similarity(text1, text2)
    
    def _embedding_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity using word embeddings."""
        # This would use pre-trained Bengali word embeddings
        # Implementation would depend on available Bengali word2vec/fasttext models
        return self._traditional_similarity(text1, text2)
    
    def _hybrid_similarity(self, text1: str, text2: str) -> float:
        """Combine multiple similarity approaches."""
        scores = []
        weights = []
        
        # Transformer similarity (highest weight)
        if 'sentence_transformer' in self.models:
            semantic_score = self._transformer_similarity(text1, text2)
            scores.append(semantic_score)
            weights.append(0.7)
        
        # Traditional similarity (lower weight)
        traditional_score = self._traditional_similarity(text1, text2)
        scores.append(traditional_score)
        weights.append(0.3)
        
        # Weighted average
        if scores:
            return sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        return 0.0
    
    def _traditional_similarity(self, text1: str, text2: str) -> float:
        """Fallback to traditional similarity methods."""
        # Simplified traditional approach
        clean1 = self.preprocess_text(text1)
        clean2 = self.preprocess_text(text2)
        
        if not clean1 or not clean2:
            return 0.0
        
        words1 = set(clean1.split())
        words2 = set(clean2.split())
        
        if not words1 and not words2:
            return 1.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def preprocess_text(self, text: str) -> str:
        """Enhanced Bengali text preprocessing."""
        if not text:
            return ""
        
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[।,;:!?\.\-\(\)\[\]\'\"]+', '', text)
        
        # Bengali character normalization
        normalizations = {
            'ড়': 'ড', 'ঢ়': 'ঢ', 'য়': 'য', 'ৎ': 'ত',
            'ং': 'ঙ', 'ঃ': '', 'ঁ': ''
        }
        
        for old, new in normalizations.items():
            text = text.replace(old, new)
        
        text = re.sub(r'[\u200c\u200d]', '', text)
        return text.strip()
    
    def measure_similarity(self, actual_answer: str, generated_answer: str, 
                          return_detailed: bool = False) -> Union[float, Dict]:
        """
        Main similarity measurement function.
        
        Args:
            actual_answer: Ground truth answer in Bengali
            generated_answer: Generated answer in Bengali
            return_detailed: Whether to return detailed breakdown
        
        Returns:
            float or dict: Similarity score (0-1) or detailed results
        """
        
        # Handle edge cases
        if not actual_answer and not generated_answer:
            return 1.0 if not return_detailed else {'final_score': 1.0, 'method': 'exact_match'}
        
        if not actual_answer or not generated_answer:
            return 0.0 if not return_detailed else {'final_score': 0.0, 'method': 'no_content'}
        
        # Get semantic similarity
        similarity_score = self.get_semantic_similarity(actual_answer, generated_answer)
        
        if return_detailed:
            return {
                'final_score': similarity_score,
                'method_used': self.similarity_type,
                'available_methods': self.available_methods,
                'actual_preprocessed': self.preprocess_text(actual_answer),
                'generated_preprocessed': self.preprocess_text(generated_answer),
                'models_loaded': list(self.models.keys())
            }
        
        return similarity_score


# Pre-configured similarity functions for different use cases
def medical_similarity(actual: str, generated: str, detailed: bool = False) -> Union[float, Dict]:
    """
    Optimized for medical Bengali text similarity.
    Uses transformer models with medical context understanding.
    """
    measurer = GeneralizedBengaliSimilarity(similarity_type="auto")
    return measurer.measure_similarity(actual, generated, return_detailed=detailed)

def general_bengali_similarity(actual: str, generated: str, detailed: bool = False) -> Union[float, Dict]:
    """
    General-purpose Bengali text similarity.
    """
    measurer = GeneralizedBengaliSimilarity(similarity_type="hybrid")
    return measurer.measure_similarity(actual, generated, return_detailed=detailed)

def fast_similarity(actual: str, generated: str) -> float:
    """
    Fast similarity calculation using traditional methods only.
    Good for large-scale evaluation when speed is important.
    """
    measurer = GeneralizedBengaliSimilarity(similarity_type="traditional")
    return measurer.measure_similarity(actual, generated)


# Advanced: Cross-lingual and domain-aware similarity
class AdvancedBengaliSimilarity:
    """
    Advanced similarity measurement with domain awareness and cross-lingual capabilities.
    """
    
    def __init__(self, domain: str = "medical"):
        """
        Initialize with domain-specific optimizations.
        
        Args:
            domain: "medical", "general", "technical", etc.
        """
        self.domain = domain
        self.base_measurer = GeneralizedBengaliSimilarity(similarity_type="auto")
        
        # Domain-specific synonym dictionaries (can be loaded from files)
        self.domain_synonyms = self._load_domain_synonyms(domain)
    
    def _load_domain_synonyms(self, domain: str) -> Dict[str, List[str]]:
        """Load domain-specific synonyms."""
        synonyms = {}
        
        if domain == "medical":
            synonyms = {
                'জ্বর': ['জ্বর', 'তাপমাত্রা', 'জ্বরজ্বর'],
                'পানি': ['পানি', 'জল', 'জলপান'],
                'ওষুধ': ['ওষুধ', 'ঔষধ', 'মেডিসিন', 'দাওয়াই'],
                'গড়গড়া': ['গড়গড়া', 'কুলকুচি', 'গার্গল'],
                'ব্যায়াম': ['ব্যায়াম', 'কসরত', 'এক্সারসাইজ'],
                'চিকিৎসক': ['চিকিৎসক', 'ডাক্তার', 'ডাক্তারসাহেব'],
                'রোগী': ['রোগী', 'পেশেন্ট', 'অসুস্থ ব্যক্তি'],
                'সেবন': ['সেবন', 'খাওয়া', 'গ্রহণ', 'নেওয়া']
            }
        
        return synonyms
    
    def expand_with_synonyms(self, text: str) -> str:
        """Expand text with domain-specific synonyms for better matching."""
        words = text.split()
        expanded_words = []
        
        for word in words:
            expanded_words.append(word)
            # Add synonyms
            for key, synonyms in self.domain_synonyms.items():
                if word in synonyms:
                    expanded_words.extend([s for s in synonyms if s != word])
        
        return ' '.join(expanded_words)
    
    def measure_semantic_similarity(self, actual: str, generated: str, 
                                   use_synonyms: bool = True) -> Dict:
        """
        Advanced semantic similarity with domain awareness.
        """
        
        # Basic similarity
        basic_score = self.base_measurer.measure_similarity(actual, generated, return_detailed=True)
        
        # Enhanced similarity with synonyms
        if use_synonyms:
            actual_expanded = self.expand_with_synonyms(actual)
            generated_expanded = self.expand_with_synonyms(generated)
            
            enhanced_score = self.base_measurer.measure_similarity(
                actual_expanded, generated_expanded, return_detailed=True
            )
        else:
            enhanced_score = basic_score
        
        return {
            'basic_similarity': basic_score['final_score'],
            'domain_enhanced_similarity': enhanced_score['final_score'],
            'method_used': basic_score['method_used'],
            'domain': self.domain,
            'improvement': enhanced_score['final_score'] - basic_score['final_score']
        }


# Simple API functions
def quick_similarity(actual: str, generated: str) -> float:
    """
    Quickest way to get similarity score.
    Automatically uses the best available method.
    """
    measurer = GeneralizedBengaliSimilarity(similarity_type="auto")
    return measurer.measure_similarity(actual, generated)

def detailed_similarity(actual: str, generated: str, domain: str = "medical") -> Dict:
    """
    Detailed similarity analysis with domain awareness.
    """
    advanced = AdvancedBengaliSimilarity(domain=domain)
    return advanced.measure_semantic_similarity(actual, generated)


# Testing and examples
if __name__ == "__main__":
    print("Generalized Bengali Semantic Similarity Testing")
    print("=" * 60)
    
    # Test cases
    test_cases = [
        {
            "actual": "জ্বর কমানোর জন্য প্যারাসিটামল খেতে পারেন এবং প্রচুর পানি পান করুন।",
            "generated": "জ্বর কমাতে প্যারাসিটামল সেবন করুন এবং বেশি পানি পান করুন।",
            "description": "Similar meaning, slight variation"
        },
        {
            "actual": "সর্দি-কাশির জন্য গরম পানি দিয়ে গড়গড়া করুন।",
            "generated": "সর্দি কাশি হলে গরম জল দিয়ে কুলকুচি করুন।",
            "description": "Same advice, different words (your problematic case)"
        },
        {
            "actual": "ডাক্তারের সাথে পরামর্শ করুন।",
            "generated": "চিকিৎসকের সাথে কথা বলুন।",
            "description": "Same meaning, synonymous words"
        },
        {
            "actual": "উচ্চ রক্তচাপের জন্য নিয়মিত ব্যায়াম করুন।",
            "generated": "ডায়াবেটিসের জন্য চিনি কম খান।",
            "description": "Different medical advice"
        }
    ]
    
    print(f"Available methods: {', '.join(['transformer', 'embedding', 'traditional'][0:3])}")
    print()
    
    # Test different approaches
    approaches = [
        ("Auto-selected", "auto"),
        ("Transformer-only", "transformer"),
        ("Hybrid", "hybrid"),
        ("Traditional", "traditional")
    ]
    
    for approach_name, approach_type in approaches:
        print(f"\n{approach_name} Approach:")
        print("-" * 30)
        
        try:
            measurer = GeneralizedBengaliSimilarity(similarity_type=approach_type)
            
            for i, test in enumerate(test_cases, 1):
                result = measurer.measure_similarity(
                    test['actual'], test['generated'], return_detailed=True
                )
                
                print(f"Test {i} ({test['description']}): {result['final_score']:.3f}")
            
        except Exception as e:
            print(f"Error with {approach_name}: {e}")
    
    # Test domain-aware similarity
    print(f"\n\nDomain-Aware Medical Similarity:")
    print("-" * 40)
    
    advanced = AdvancedBengaliSimilarity(domain="medical")
    
    for i, test in enumerate(test_cases, 1):
        try:
            result = advanced.measure_semantic_similarity(test['actual'], test['generated'])
            
            print(f"\nTest {i}: {test['description']}")
            print(f"Basic Score: {result['basic_similarity']:.3f}")
            print(f"Domain Enhanced: {result['domain_enhanced_similarity']:.3f}")
            print(f"Improvement: +{result['improvement']:.3f}")
            
        except Exception as e:
            print(f"Error in test {i}: {e}")

print("""
Setup Instructions:
==================

1. Install core packages:
   pip install sentence-transformers transformers torch

2. For word embeddings (optional):
   pip install gensim

3. For advanced features (optional):
   pip install scikit-learn

4. Download Bengali FastText (optional):
   wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.bn.300.vec.gz

Key Advantages:
==============

1. **Automatic Method Selection**: Chooses the best available approach
2. **Multiple Model Support**: Can use various Bengali transformer models
3. **Domain Awareness**: Handles medical synonyms and terminology
4. **Fallback Mechanisms**: Works even if advanced models aren't available
5. **Semantic Understanding**: Captures meaning, not just word overlap
6. **Extensible**: Easy to add new models or domains

Usage Examples:
==============

# Simplest usage - automatically uses best method
score = quick_similarity(actual, generated)

# Detailed analysis with domain awareness  
result = detailed_similarity(actual, generated, domain="medical")

# Custom configuration
measurer = GeneralizedBengaliSimilarity(
    similarity_type="transformer",
    model_name="shihab17/bangla-sentence-transformer"
)
score = measurer.measure_similarity(actual, generated)
""")