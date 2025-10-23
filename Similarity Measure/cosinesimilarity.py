from sentence_transformers import SentenceTransformer, util
from sklearn.metrics import f1_score
import re

class BengaliSimilarity:
    def __init__(self, model_name="l3cube-pune/bengali-sentence-similarity-sbert"):
        self.model = SentenceTransformer(model_name)

    def _preprocess(self, text):
        # Lowercase + remove punctuation for token-level comparison
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)  
        tokens = text.split()
        return tokens

    def measure_similarity(self, actual_answer, generated_answer):
        # 1. Cosine similarity
        embeddings = self.model.encode([actual_answer, generated_answer])
        cosine_sim = util.cos_sim(embeddings[0], embeddings[1]).item()

        # 2. F1 score (based on token overlap)
        actual_tokens = self._preprocess(actual_answer)
        generated_tokens = self._preprocess(generated_answer)

        # Build vocabulary
        vocab = list(set(actual_tokens + generated_tokens))
        y_true = [1 if word in actual_tokens else 0 for word in vocab]
        y_pred = [1 if word in generated_tokens else 0 for word in vocab]

        f1 = f1_score(y_true, y_pred, zero_division=0)

        return {"cosine_similarity": cosine_sim, "f1_score": f1}
sim = BengaliSimilarity()

actual = "এই ওষুধটি সকালে খাবার পর নিন।"
generated = "ঔষধটি দুপুরে খাওয়ার পর নিন।"

result = sim.measure_similarity(actual, generated)
print(result)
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
for i, test in enumerate(test_cases, 1):
                result = sim.measure_similarity(
                    test['actual'], test['generated']
                )
                
                print(f"Test {i} ({test['description']}): {result}")
            