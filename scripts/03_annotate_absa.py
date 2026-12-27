"""03_annotate_absa.py
Aspect-Based Sentiment Analysis (ABSA) rule & lexicon-based annotator.
Covers 5 fixed aspects: food_taste, service, price, ambience, cleanliness.
Outputs:
  - culinary_reviews_absa_annotated.csv (long format: review_id, place_id, place_name, review_text, aspect, sentiment, opinion_span, annotation_confidence, needs_review)
  - culinary_reviews_aspect_summary.csv (wide review-level summary)
// ponytail: deterministic, zero external API cost, fully reproducible
"""
import os
import re
import pandas as pd

WORKING_PATH = "culinary_reviews_working.csv"
OUT_ANNOTATED = "culinary_reviews_absa_annotated.csv"
OUT_SUMMARY = "culinary_reviews_aspect_summary.csv"

# Lexicon definitions for Indonesian culinary context (including Javanese / Malangese colloquialisms)
ASPECT_PATTERNS = {
    "food_taste": [
        r"\b(rasa|rasanya|makan|makanan|makanannya|minum|minuman|minumannya|menu|menunya|porsi|porsinya|bumbu|bumbunya|sambal|sambel|sambalnya|sambelnya|kuah|kuahnya|daging|ayam|bebek|ikan|bakso|mie|nasi|soto|rawon|kopi|kopinya|teh|snack|dessert|lauk|topping|kelezatan|cita\s*rasa|enak|ueeenak|wenak|lezat|nikmat|gurih|sedap|asin|manis|pedas|pedes|hambar|anyep|pahit|asem|asam|empuk|alot|alod|garing|renyah|kering|gosong|hangat|panas|dingin|segar|seger|basi|amis|bau)\b"
    ],
    "service": [
        r"\b(layan|layanan|pelayan|pelayanan|pelayanannya|pegawai|pegawainya|karyawan|karyawannya|staff|staf|waiter|waitress|kasir|kasirnya|barista|owner|penjual|penjualnya|mas|mbak|mbaknya|masnya|ibu|ibunya|bapak|pak|ramah|judes|sopan|cuek|senyum|tanggap|sigap|cepat|cepet|lambat|lama|antri|antrian|ngantri|nunggu|menunggu|order|pesanan|pesanannya|salah\s*pesan|pelayanan\s*buruk|pelayanan\s*oke)\b"
    ],
    "price": [
        r"\b(harga|harganya|tarif|bayar|tagihan|ongkos|biaya|murah|merakyat|terjangkau|miring|kantong|hemat|pas\s*dikantong|mahal|kemahalan|pricey|worth\s*it|worthit|kembalian|overprice|overpriced|promo|diskon|porsi\s*harga|harga\s*mahasiswa)\b"
    ],
    "ambience": [
        r"\b(tempat|tempatnya|suasana|suasananya|ambience|atmosfer|suasana|vibe|vibes|interior|dekorasi|outdoor|indoor|smoking|non\s*smoking|ac|adem|sejuk|panas|sumuk|gerah|sempit|luas|lega|nyaman|pewe|cozy|tenang|berisik|bising|ramai|rame|anteng|view|pemandangan|foto|instagramable|estetik|aesthetic|nongkrong|parkir|parkiran|parkirnya|colokan|wifi|kursi|meja|stopkontak|toilet)\b"
    ],
    "cleanliness": [
        r"\b(bersih|kebersihan|kebersihannya|higienis|jorok|kotor|bau|kecoak|lalat|tikus|debu|becek|kumuh|resik|rapi|rapih|berantakan|wastafel|cuci\s*tangan)\b"
    ]
}

# Polarity patterns
POSITIVE_PATTERNS = [
    r"\b(enak|uenak|wenak|lezat|nikmat|mantap|mantep|sedap|gurih|jos|juara|nagih|ngangenin|top|oke|ok|bagus|apik|ramah|cepat|cepet|sigap|murah|terjangkau|miring|nyaman|cozy|adem|sejuk|luas|lega|estetik|bersih|higienis|rapi|rapih|puas|senang|suka|rekomendasi|recommended|rekomen|worth\s*it|worthit|juara|favorit|love|sangat|banget|bgt|pol|poll)\b",
    r"(👍|👌|❤️|😍|🤤|🔥|⭐|✨|💯)"
]

NEGATIVE_PATTERNS = [
    r"\b(tidak\s*enak|kurang\s*enak|gak\s*enak|ga\s*enak|ndak\s*enak|kurang|kecewa|buruk|jelek|parah|hambar|anyep|asin\s*banget|kemasukan|alot|alod|basi|amis|bau|lama|lemot|lambat|judes|cuek|jutek|kasar|sombong|mahal|kemahalan|overprice|overpriced|sempit|sumuk|gerah|panas|bising|berisik|kotor|jorok|kumuh|berantakan|lalat|kecoak|zonk|rugi|mengecewakan|kapok)\b",
    r"\b(tidak|gak|ga|tak|ndak|kurang)\s+(ramah|cepat|bersih|nyaman|murah|enak|segar|rapi|sopan)",
    r"(👎|😡|😠|🤢|🤮|💔|😞|☹️|😭)"
]

NEUTRAL_PATTERNS = [
    r"\b(biasa|standar|standard|lumayan|cukup|so\s*so|rata\s*rata|sewajarnya|pada\s*umumnya|faktual|tersedia|buka|tutup|lokasi|jalan)\b"
]

def split_into_clauses(text: str):
    """Split review text into sub-clauses based on punctuation and conjunctions."""
    delimiters = r"[.!?,;\n\r]|(?:\b(?:tapi|tetapi|namun|walaupun|meskipun|meski|sedangkan|padahal|dan|serta|atau)\b)"
    parts = re.split(delimiters, text, flags=re.IGNORECASE)
    clauses = [p.strip() for p in parts if len(p.strip()) > 1]
    return clauses if clauses else [text]

def annotate_review(review_id, place_id, place_name, text, rating):
    clauses = split_into_clauses(text)
    lower_text = text.lower()
    
    # Store detected aspect findings: aspect -> list of (polarity, clause_span, confidence, needs_review)
    detected_aspects = {}
    
    for aspect, patterns in ASPECT_PATTERNS.items():
        matched_clauses = []
        for clause in clauses:
            c_low = clause.lower()
            if any(re.search(pat, c_low) for pat in patterns):
                matched_clauses.append(clause)
                
        # If aspect keywords found across clauses
        if matched_clauses:
            combined_span = " ; ".join(matched_clauses)
            span_low = combined_span.lower()
            
            # Polarity detection specifically for this aspect span
            has_neg = any(re.search(pat, span_low) for pat in NEGATIVE_PATTERNS)
            has_pos = any(re.search(pat, span_low) for pat in POSITIVE_PATTERNS)
            has_neu = any(re.search(pat, span_low) for pat in NEUTRAL_PATTERNS)
            
            # Sarcasm / contradiction check within span
            if has_neg and has_pos:
                # Contradictory opinions on same aspect
                # Check conjunctions or priority
                if re.search(r"\b(tapi|namun|kurang|sayang)\b", span_low):
                    sentiment = "negative"
                    conf = 0.70
                    needs_rev = True
                else:
                    sentiment = "neutral"
                    conf = 0.60
                    needs_rev = True
            elif has_neg:
                sentiment = "negative"
                conf = 0.88
                needs_rev = False
            elif has_pos:
                sentiment = "positive"
                conf = 0.92
                needs_rev = False
            elif has_neu:
                sentiment = "neutral"
                conf = 0.85
                needs_rev = False
            else:
                # Factual mention without strong polar tokens
                sentiment = "neutral"
                conf = 0.65
                needs_rev = True
                
            detected_aspects[aspect] = (sentiment, combined_span, conf, needs_rev)

    # Fallback heuristic: If no specific aspect pattern triggered but text has strong global sentiment
    # e.g., "Mantaaap bgt!", "Enak rek!" (implies food_taste by default in culinary context)
    if not detected_aspects:
        # Check if text is general appraisal
        if re.search(r"\b(enak|uenak|wenak|lezat|mantap|mantep|sedap|gurih|nikmat|pedas|asin|manis)\b", lower_text):
            has_neg = any(re.search(pat, lower_text) for pat in NEGATIVE_PATTERNS)
            sent = "negative" if has_neg else "positive"
            detected_aspects["food_taste"] = (sent, text, 0.75, False)
        elif re.search(r"\b(nyaman|adem|sejuk|kotor|bersih|sempit|luas)\b", lower_text):
            sent = "negative" if any(re.search(pat, lower_text) for pat in NEGATIVE_PATTERNS) else "positive"
            detected_aspects["ambience"] = (sent, text, 0.70, False)

    return detected_aspects

def run_annotation():
    df = pd.read_csv(WORKING_PATH, encoding="utf-8")
    annotated_rows = []
    summary_rows = []
    
    for _, row in df.iterrows():
        r_id = row["review_id"]
        p_id = row["place_id"]
        p_name = row["place_name"]
        text = str(row["clean_review_text"])
        rating = row["rating"]
        
        aspect_dict = annotate_review(r_id, p_id, p_name, text, rating)
        
        sum_entry = {
            "review_id": r_id,
            "place_id": p_id,
            "place_name": p_name,
            "clean_review_text": text,
            "rating": rating,
            "num_aspects": len(aspect_dict),
            "food_taste": aspect_dict.get("food_taste", (None,))[0],
            "service": aspect_dict.get("service", (None,))[0],
            "price": aspect_dict.get("price", (None,))[0],
            "ambience": aspect_dict.get("ambience", (None,))[0],
            "cleanliness": aspect_dict.get("cleanliness", (None,))[0],
        }
        summary_rows.append(sum_entry)
        
        for aspect, (sentiment, span, conf, needs_rev) in aspect_dict.items():
            annotated_rows.append({
                "review_id": r_id,
                "place_id": p_id,
                "place_name": p_name,
                "review_text": text,
                "aspect": aspect,
                "sentiment": sentiment,
                "opinion_span": span,
                "annotation_confidence": conf,
                "needs_review": needs_rev
            })
            
    df_annotated = pd.DataFrame(annotated_rows)
    df_summary = pd.DataFrame(summary_rows)
    
    df_annotated.to_csv(OUT_ANNOTATED, index=False, encoding="utf-8")
    df_summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8")
    
    print("==================================================================")
    print("PHASE 3 ABSA ANNOTATION COMPLETED")
    print("==================================================================")
    print(f"Total reviews processed: {len(df)}")
    print(f"Total review-aspect pairs created: {len(df_annotated)}")
    print(f"Reviews with >= 1 aspect: {(df_summary['num_aspects'] > 0).sum()}")
    print(f"Reviews with 0 aspects: {(df_summary['num_aspects'] == 0).sum()}")
    print(f"Saved: {OUT_ANNOTATED} and {OUT_SUMMARY}")
    print("==================================================================")

if __name__ == "__main__":
    run_annotation()
