"""
Culinary Review Collector v3
================================
Key improvements over v2:
  - Fix scroll container detection (use the scrollable div INSIDE the reviews tab)
  - Increase MAX_SCROLLS to 80 for deep review extraction
  - Smarter name matching with retry variations for unresolved places
  - Dedup against existing CSV before appending
  - Priority ordering: businesses with fewest reviews first
  - Separate output files (v3)
"""

import csv
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

try:
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

# ── Config ──────────────────────────────────────────────────
BASE         = os.path.dirname(os.path.abspath(__file__))
KML_FILE     = os.path.join(BASE, "data", "raw", "Culinary Map by @yuwonooktav (2).kml")
EXISTING_CSV = os.path.join(BASE, "data", "raw", "culinary_reviews_raw.csv")
OUTPUT_CSV   = os.path.join(BASE, "data", "raw", "culinary_reviews_raw_v3.csv")
LOG_CSV      = os.path.join(BASE, "logs", "collection_log_v3.csv")
PROGRESS_FILE= os.path.join(BASE, "logs", "collection_progress_v3.json")
LOG_FILE     = os.path.join(BASE, "logs", "collection_v3.log")

MIN_DELAY   = 2.0
MAX_DELAY   = 4.5
MAX_RETRIES = 2
SAVE_EVERY  = 10
MAX_SCROLLS = 80  # Much higher for deep extraction

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(open(sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False)),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

REVIEW_COLS = [
    "review_id", "place_id", "place_name", "category",
    "rating", "review_text", "review_date", "source", "review_language",
]
LOG_COLS = ["place_id", "place_name", "status", "reviews_collected",
            "new_reviews", "total_available", "error"]


# ════════════════════════════════════════════════════════════
# KML PARSER
# ════════════════════════════════════════════════════════════

def strip_cdata(text):
    if not text:
        return ""
    text = re.sub(r"<!\[CDATA\[", "", text)
    text = re.sub(r"\]\]>", "", text)
    if BS4_AVAILABLE:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    else:
        text = re.sub(r"<[^>]+>", " ", text)
    return text.strip()


def parse_kml(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    content = re.sub(r'\s+xmlns="[^"]+"', "", content)
    root = ET.fromstring(content)
    doc = root.find("Document")
    if doc is None:
        doc = root
    folders = doc.findall("Folder") or [doc]
    places = []
    for folder in folders:
        fn = folder.find("name")
        folder_name = fn.text.strip() if fn is not None and fn.text else "Unknown"
        for pm in folder.findall("Placemark"):
            ne = pm.find("name")
            name = strip_cdata((ne.text or "") if ne is not None else "").strip()
            de = pm.find("description")
            description = strip_cdata((de.text or "") if de is not None else "")
            ce = pm.find(".//coordinates")
            lat = lon = None
            if ce is not None and ce.text:
                parts = ce.text.strip().split(",")
                if len(parts) >= 2:
                    try:
                        lon, lat = float(parts[0]), float(parts[1])
                    except ValueError:
                        pass
            pid = "PL" + hashlib.md5(f"{name}|{lat}|{lon}".encode()).hexdigest()[:10].upper()
            gmaps_url = ""
            m = re.search(r"https?://(?:maps\.google|goo\.gl|google\.com/maps)[^\s\"<>]+", description)
            if m:
                gmaps_url = m.group(0)
            places.append({
                "place_id": pid, "place_name": name, "category": folder_name,
                "latitude": lat, "longitude": lon,
                "description": description, "google_maps_url": gmaps_url,
            })
    log.info(f"KML parsed: {len(places)} places")
    return places


# ════════════════════════════════════════════════════════════
# EXISTING DATA LOADER
# ════════════════════════════════════════════════════════════

def load_existing_reviews(csv_path):
    """Load existing reviews. Returns (list_of_dicts, set_of_review_ids, set_of_fingerprints, dict_of_counts)."""
    reviews = []
    review_ids = set()
    fingerprints = set()
    counts = {}  # place_id -> count

    if not os.path.exists(csv_path):
        return reviews, review_ids, fingerprints, counts

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            reviews.append(row)
            rid = row.get("review_id", "")
            if rid:
                review_ids.add(rid)
            # fingerprint
            fp = hashlib.md5(
                f"{row.get('place_id','')}|{row.get('rating','')}|{row.get('review_text','')}|{row.get('review_date','')}".encode("utf-8")
            ).hexdigest()
            fingerprints.add(fp)
            pid = row.get("place_id", "")
            counts[pid] = counts.get(pid, 0) + 1

    log.info(f"Loaded existing: {len(reviews)} reviews, {len(counts)} businesses")
    return reviews, review_ids, fingerprints, counts


# ════════════════════════════════════════════════════════════
# NAME MATCHING
# ════════════════════════════════════════════════════════════

def normalize(s):
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def name_score(kml_name, candidate):
    k = normalize(kml_name)
    c = normalize(candidate)
    if not k or not c:
        return 0.0
    if k == c:
        return 1.0
    if k in c:
        return 0.9
    if c in k:
        return 0.85
    k_words = set(k.split())
    c_words = set(c.split())
    if not k_words:
        return 0.0
    overlap = len(k_words & c_words) / len(k_words)
    return overlap


def best_result_index(kml_name, candidates):
    if not candidates:
        return 0
    scores = [name_score(kml_name, c) for c in candidates]
    best = max(range(len(scores)), key=lambda i: scores[i])
    if scores[best] < 0.3:
        return -1  # No good match
    return best


def generate_search_variations(name, lat, lon):
    """Generate multiple search queries for harder-to-find businesses."""
    variations = [name]
    # Remove special chars and quotes
    clean = re.sub(r'["\'\(\)&]', ' ', name).strip()
    clean = re.sub(r'\s+', ' ', clean)
    if clean != name:
        variations.append(clean)
    # Try adding "Malang" (most businesses are in Malang area)
    if lat and lon and -8.1 < lat < -7.8 and 112.4 < lon < 112.8:
        variations.append(f"{name} Malang")
        if clean != name:
            variations.append(f"{clean} Malang")
    # Try just the main words (remove common prefixes)
    for prefix in ["Warung ", "Depot ", "Kedai ", "Rumah Makan ", "RM "]:
        if name.startswith(prefix):
            short = name[len(prefix):]
            if len(short) > 3:
                variations.append(short)
    return variations[:4]  # max 4 attempts


# ════════════════════════════════════════════════════════════
# UTILITIES
# ════════════════════════════════════════════════════════════

def detect_language(text):
    if not text:
        return ""
    id_words = ["yang","dan","di","ini","itu","tidak","sangat","enak","bagus",
                "banget","juga","sudah","dengan","dari","untuk","saya"]
    lower = text.lower()
    if sum(1 for w in id_words if re.search(r"\b" + w + r"\b", lower)) >= 2:
        return "id"
    en_words = ["the","and","is","are","was","good","great","food","place",
                "nice","very","but","this","here"]
    if sum(1 for w in en_words if re.search(r"\b" + w + r"\b", lower)) >= 2:
        return "en"
    return "unknown"


def make_review_id(place_id, reviewer, text):
    src = f"{place_id}|{reviewer}|{text[:60]}".encode("utf-8")
    return "RV" + hashlib.md5(src).hexdigest()[:12].upper()


def make_fingerprint(place_id, rating, text, date):
    src = f"{place_id}|{rating}|{text}|{date}".encode("utf-8")
    return hashlib.md5(src).hexdigest()


def random_delay(a=None, b=None):
    time.sleep(random.uniform(a or MIN_DELAY, b or MAX_DELAY))


# ════════════════════════════════════════════════════════════
# SCRAPER
# ════════════════════════════════════════════════════════════

class GoogleMapsReviewScraper:

    def __init__(self, headless=True):
        self._pw = self._browser = self._ctx = self._page = None
        self.headless = headless

    def start(self):
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self.headless,
            args=["--disable-blink-features=AutomationControlled",
                  "--no-sandbox", "--disable-dev-shm-usage"],
        )
        self._ctx = self._browser.new_context(
            viewport={"width": 1280, "height": 900},
            locale="id-ID",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        self._page = self._ctx.new_page()
        self._page.route("**/*.{png,jpg,jpeg,gif,webp,woff,woff2,ttf}", lambda r: r.abort())
        log.info("Browser started")

    def stop(self):
        try:
            self._browser and self._browser.close()
            self._pw and self._pw.stop()
        except Exception:
            pass

    def _goto(self, url, timeout=30000):
        try:
            self._page.goto(url, timeout=timeout, wait_until="domcontentloaded")
            return True
        except Exception:
            return False

    # ── Search & resolve ────────────────────────────────────

    def search_and_open_place(self, name, lat, lon):
        """Search, pick best match, click. Returns URL or None."""
        variations = generate_search_variations(name, lat, lon)

        for query in variations:
            encoded = urllib.parse.quote(query)
            if lat and lon:
                url = (f"https://www.google.com/maps/search/?api=1"
                       f"&query={encoded}&center={lat},{lon}")
            else:
                url = f"https://www.google.com/maps/search/?api=1&query={encoded}"

            if not self._goto(url):
                continue
            random_delay(2.5, 4.0)

            # Already on a single place page?
            if "/maps/place/" in self._page.url:
                return self._page.url

            # Get result cards
            cards = self._page.query_selector_all(".hfpxzc")
            if not cards:
                continue

            labels = []
            for c in cards:
                lbl = c.get_attribute("aria-label") or ""
                if not lbl:
                    try:
                        lbl = c.inner_text()[:100]
                    except Exception:
                        pass
                labels.append(lbl)

            best_idx = best_result_index(name, labels)
            if best_idx < 0:
                continue  # try next variation

            try:
                cards[best_idx].click()
            except Exception:
                continue

            random_delay(3.0, 4.5)

            try:
                self._page.wait_for_selector("h1.DUwDvf", timeout=10000)
            except PlaywrightTimeout:
                pass

            if "/maps/place/" in self._page.url:
                return self._page.url

        return None

    # ── Reviews tab ─────────────────────────────────────────

    def click_reviews_tab(self):
        """Click the 'Ulasan'/'Reviews' tab."""
        try:
            tabs = self._page.query_selector_all("[role='tab']")
            for tab in tabs:
                try:
                    txt = tab.inner_text().strip().lower()
                    if txt in ("ulasan", "reviews", "review"):
                        tab.click()
                        random_delay(2.0, 3.5)
                        return True
                except Exception:
                    pass
        except Exception:
            pass

        # Fallback: button with specific aria-label
        try:
            buttons = self._page.query_selector_all("button[aria-label*='Ulasan']")
            for btn in buttons:
                lbl = btn.get_attribute("aria-label") or ""
                if lbl.startswith("Ulasan untuk") or lbl.startswith("Reviews for"):
                    btn.click()
                    random_delay(2.0, 3.5)
                    return True
        except Exception:
            pass

        return False

    # ── Sort by newest (optional, gets different reviews) ───

    def sort_by_newest(self):
        """Try to sort reviews by newest to get different set."""
        try:
            sort_btn = self._page.query_selector("button[aria-label*='Urutkan'], button[aria-label*='Sort']")
            if sort_btn:
                sort_btn.click()
                random_delay(1.0, 2.0)
                # Click "Terbaru" / "Newest"
                menu_items = self._page.query_selector_all("[role='menuitemradio'], [data-index]")
                for item in menu_items:
                    try:
                        txt = item.inner_text().strip().lower()
                        if txt in ("terbaru", "newest"):
                            item.click()
                            random_delay(2.0, 3.0)
                            return True
                    except Exception:
                        pass
        except Exception:
            pass
        return False

    # ── Expand & scroll ─────────────────────────────────────

    def expand_reviews(self):
        """Click 'Selengkapnya'/'More' buttons."""
        try:
            more_btns = self._page.query_selector_all(
                "button.w8nwRe, button[jsaction*='pane.review.expandReview'], button[aria-label='Lihat selengkapnya']"
            )
            for btn in more_btns:
                try:
                    btn.click()
                    time.sleep(0.15)
                except Exception:
                    pass
        except Exception:
            pass

    def scroll_reviews(self):
        """Scroll the reviews panel to load all reviews."""
        # The key fix: find the scrollable container properly
        # After clicking reviews tab, the scrollable div is typically
        # the div.m6QErb.DxyBCb or the parent scrollable container
        container = None

        # Strategy 1: Find m6QErb with DxyBCb class (the main scrollable pane)
        try:
            c = self._page.query_selector(".m6QErb.DxyBCb")
            if c:
                container = c
        except Exception:
            pass

        # Strategy 2: Find m6QErb that has review cards as children
        if not container:
            try:
                all_m6 = self._page.query_selector_all(".m6QErb")
                for m in all_m6:
                    try:
                        if m.query_selector(".jftiEf, [data-review-id]"):
                            container = m
                            break
                    except Exception:
                        pass
            except Exception:
                pass

        # Strategy 3: Use evaluate to find scrollable parent of review cards
        if not container:
            try:
                container = self._page.evaluate_handle("""
                    () => {
                        const card = document.querySelector('.jftiEf, [data-review-id]');
                        if (!card) return null;
                        let el = card.parentElement;
                        while (el) {
                            if (el.scrollHeight > el.clientHeight + 50) return el;
                            el = el.parentElement;
                        }
                        return null;
                    }
                """)
                if container and not container.evaluate("el => el !== null"):
                    container = None
            except Exception:
                container = None

        prev_count = 0
        stale_rounds = 0
        for i in range(MAX_SCROLLS):
            if container:
                try:
                    self._page.evaluate("(el) => el.scrollBy(0, 3000)", container)
                except Exception:
                    try:
                        self._page.evaluate("window.scrollBy(0, 3000)")
                    except Exception:
                        pass
            else:
                try:
                    self._page.evaluate("window.scrollBy(0, 3000)")
                except Exception:
                    pass

            random_delay(1.2, 2.0)

            try:
                count = len(self._page.query_selector_all(".jftiEf, [data-review-id]"))
                if count == prev_count:
                    stale_rounds += 1
                    if stale_rounds >= 3:
                        break
                else:
                    stale_rounds = 0
                prev_count = count
            except Exception:
                pass

        # After scrolling, expand truncated texts
        self.expand_reviews()

    # ── Extract ──────────────────────────────────────────────

    def extract_reviews(self, place_id, place_name, category, lat, lon, gmaps_url):
        reviews = []
        seen = set()

        try:
            cards = self._page.query_selector_all(".jftiEf, .GHT2ce, [data-review-id]")
        except Exception:
            return reviews

        for card in cards:
            try:
                rv = self._extract_one(card, place_id, place_name, category, lat, lon, gmaps_url)
                if rv and rv["review_id"] not in seen:
                    seen.add(rv["review_id"])
                    reviews.append(rv)
            except Exception:
                pass

        return reviews

    def _extract_one(self, card, place_id, place_name, category, lat, lon, gmaps_url):
        reviewer = ""
        try:
            el = card.query_selector(".d4r55")
            if el:
                reviewer = el.inner_text().strip()
        except Exception:
            pass

        rating = None
        for sel in [".kvMYJc[aria-label]", "span[role='img'][aria-label*='bintang']",
                    "span[role='img'][aria-label*='star']", "[aria-label*='bintang']"]:
            try:
                el = card.query_selector(sel)
                if el:
                    lbl = el.get_attribute("aria-label") or ""
                    nums = re.findall(r"(\d+(?:[.,]\d+)?)", lbl)
                    if nums:
                        rating = round(float(nums[0].replace(",", ".")))
                        break
            except Exception:
                pass

        if rating is None:
            try:
                el = card.query_selector(".kvMYJc")
                if el:
                    filled = el.inner_text().count("\ue838")
                    if filled > 0:
                        rating = filled
            except Exception:
                pass

        review_text = ""
        try:
            el = card.query_selector(".wiI7pd")
            if el:
                review_text = el.inner_text().strip()
        except Exception:
            pass
        if not review_text:
            try:
                el = card.query_selector(".MyEned")
                if el:
                    review_text = el.inner_text().strip()
            except Exception:
                pass

        review_date = ""
        try:
            el = card.query_selector(".rsqaWe")
            if el:
                review_date = el.inner_text().strip()
        except Exception:
            pass

        if not review_text and rating is None:
            return None

        lang = detect_language(review_text)
        review_id = make_review_id(place_id, reviewer, review_text)

        return {
            "review_id":       review_id,
            "place_id":        place_id,
            "place_name":      place_name,
            "category":        category,
            "rating":          rating if rating is not None else "",
            "review_text":     review_text,
            "review_date":     review_date,
            "source":          "Google Maps",
            "review_language": lang,
        }

    # ── Full collection flow ─────────────────────────────────

    def collect(self, place):
        name  = place["place_name"]
        lat   = place["latitude"]
        lon   = place["longitude"]
        cat   = place["category"]
        pid   = place["place_id"]
        g_url = place.get("google_maps_url", "")

        # Navigate to place
        if g_url and "google.com/maps/place/" in g_url:
            ok = self._goto(g_url)
            if not ok:
                return [], "failed", "Nav failed"
            random_delay(2.5, 4.0)
            try:
                self._page.wait_for_selector("h1.DUwDvf", timeout=8000)
            except PlaywrightTimeout:
                pass
        else:
            final_url = self.search_and_open_place(name, lat, lon)
            if not final_url:
                return [], "unresolved", "No match"

        # Click reviews tab
        self.click_reviews_tab()
        random_delay(1.5, 2.5)

        # Scroll to load all reviews
        self.scroll_reviews()

        # Extract
        reviews = self.extract_reviews(pid, name, cat, lat, lon,
                                       self._page.url if self._page else "")

        if not reviews:
            try:
                h1 = self._page.query_selector("h1.DUwDvf")
                has_name = h1 and h1.inner_text().strip()
            except Exception:
                has_name = False
            return [], ("no_reviews" if has_name else "unresolved"), ""

        return reviews, "success", ""


# ════════════════════════════════════════════════════════════
# PROGRESS / CSV
# ════════════════════════════════════════════════════════════

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"processed_ids": [], "total_reviews": 0}


def save_progress(progress):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f)


def init_csv(path, cols):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=cols, extrasaction="ignore").writeheader()


def append_reviews_csv(rows):
    if not rows:
        return
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS, extrasaction="ignore")
        for r in rows:
            w.writerow(r)


def append_log(entry):
    with open(LOG_CSV, "a", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore").writerow(entry)


# ════════════════════════════════════════════════════════════
# PRIORITIZATION
# ════════════════════════════════════════════════════════════

def prioritize_places(places, existing_counts, processed_ids):
    """Sort places by priority: least reviews first, unprocessed first."""
    remaining = [p for p in places if p["place_id"] not in processed_ids]

    def sort_key(p):
        pid = p["place_id"]
        count = existing_counts.get(pid, 0)
        # Priority buckets: 0 reviews -> 0, 1-5 -> 1, 6-10 -> 2, etc.
        if count == 0:
            bucket = 0
        elif count <= 5:
            bucket = 1
        elif count <= 10:
            bucket = 2
        elif count <= 20:
            bucket = 3
        else:
            bucket = 4
        return (bucket, count)

    remaining.sort(key=sort_key)
    return remaining


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    log.info("=" * 50)
    log.info("Culinary Review Collector v3")
    log.info(f"Time: {datetime.now().isoformat()}")
    log.info("=" * 50)

    if not PLAYWRIGHT_AVAILABLE:
        log.error("playwright missing")
        sys.exit(1)

    # Parse KML
    places = parse_kml(KML_FILE)

    # Load existing data
    existing_reviews, existing_ids, existing_fps, existing_counts = \
        load_existing_reviews(EXISTING_CSV)

    # Copy existing reviews to v3 output if v3 doesn't exist yet
    if not os.path.exists(OUTPUT_CSV):
        init_csv(OUTPUT_CSV, REVIEW_COLS)
        if existing_reviews:
            log.info(f"Copying {len(existing_reviews)} existing reviews to v3 output")
            with open(OUTPUT_CSV, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=REVIEW_COLS, extrasaction="ignore")
                for r in existing_reviews:
                    w.writerow(r)
    else:
        # If v3 already exists, load its data too
        v3_reviews, v3_ids, v3_fps, v3_counts = load_existing_reviews(OUTPUT_CSV)
        existing_ids.update(v3_ids)
        existing_fps.update(v3_fps)
        for pid, cnt in v3_counts.items():
            existing_counts[pid] = max(existing_counts.get(pid, 0), cnt)

    init_csv(LOG_CSV, LOG_COLS)

    # Load progress
    progress = load_progress()
    processed = set(progress.get("processed_ids", []))
    total_new = progress.get("total_new_reviews", 0)

    # Prioritize
    remaining = prioritize_places(places, existing_counts, processed)
    log.info(f"Remaining: {len(remaining)} / {len(places)} (done: {len(processed)})")
    log.info(f"Existing reviews: {len(existing_ids)}")

    if not remaining:
        log.info("All done.")
        return

    scraper = GoogleMapsReviewScraper(headless=True)
    scraper.start()

    try:
        for i, place in enumerate(remaining, 1):
            pid  = place["place_id"]
            name = place["place_name"]
            existing_cnt = existing_counts.get(pid, 0)
            log.info(f"-- [{i}/{len(remaining)}] {name} (existing: {existing_cnt})")

            reviews, status, error = [], "failed", ""

            for attempt in range(MAX_RETRIES):
                try:
                    reviews, status, error = scraper.collect(place)
                    break
                except Exception as e:
                    error = str(e)
                    random_delay(4, 7)

            # Dedup against existing
            new_reviews = []
            for rv in reviews:
                rid = rv["review_id"]
                fp = make_fingerprint(rv["place_id"], rv["rating"],
                                      rv["review_text"], rv["review_date"])
                if rid not in existing_ids and fp not in existing_fps:
                    new_reviews.append(rv)
                    existing_ids.add(rid)
                    existing_fps.add(fp)

            if new_reviews:
                append_reviews_csv(new_reviews)
                total_new += len(new_reviews)
                existing_counts[pid] = existing_cnt + len(new_reviews)
                log.info(f"  +{len(new_reviews)} new (total collected: {len(reviews)}, cumulative new: {total_new})")
            elif reviews:
                log.info(f"  {len(reviews)} reviews but all duplicates")
            else:
                log.info(f"  x {status}: {error}")

            append_log({
                "place_id": pid, "place_name": name, "status": status,
                "reviews_collected": len(reviews), "new_reviews": len(new_reviews),
                "total_available": existing_counts.get(pid, 0), "error": error,
            })

            processed.add(pid)
            progress["processed_ids"] = list(processed)
            progress["total_new_reviews"] = total_new

            if i % SAVE_EVERY == 0:
                save_progress(progress)
                log.info(f"  [checkpoint] {len(processed)} done, {total_new} new reviews")

            random_delay()

    except KeyboardInterrupt:
        log.info("Interrupted")
    finally:
        save_progress(progress)
        scraper.stop()

    # Final report
    final_reviews = 0
    final_biz = set()
    star_counts = {1:0, 2:0, 3:0, 4:0, 5:0}
    biz_review_counts = {}
    with_text = 0

    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                final_reviews += 1
                pid = row.get("place_id", "")
                final_biz.add(pid)
                biz_review_counts[pid] = biz_review_counts.get(pid, 0) + 1
                if row.get("review_text", "").strip():
                    with_text += 1
                try:
                    r = int(float(row.get("rating") or 0))
                    if 1 <= r <= 5:
                        star_counts[r] += 1
                except Exception:
                    pass

    buckets = {"0": 0, "1-5": 0, "6-10": 0, "11-20": 0, "21-50": 0, "50+": 0}
    all_pids = set(p["place_id"] for p in places)
    for pid in all_pids:
        cnt = biz_review_counts.get(pid, 0)
        if cnt == 0:     buckets["0"]     += 1
        elif cnt <= 5:   buckets["1-5"]   += 1
        elif cnt <= 10:  buckets["6-10"]  += 1
        elif cnt <= 20:  buckets["11-20"] += 1
        elif cnt <= 50:  buckets["21-50"] += 1
        else:            buckets["50+"]   += 1

    log.info("\n===== DATA COLLECTION RESULT =====")
    log.info(f"Original KML businesses: {len(places)}")
    log.info(f"Businesses resolved: {len(final_biz)}")
    log.info(f"Businesses unresolved: {len(places) - len(final_biz)}")
    log.info(f"Businesses with reviews: {len(biz_review_counts)}")
    log.info(f"Total reviews before: {len(existing_reviews)}")
    log.info(f"New reviews collected: {total_new}")
    log.info(f"Total unique reviews: {final_reviews}")
    log.info(f"Reviews with text: {with_text}")
    log.info(f"Businesses with 0 reviews: {buckets['0']}")
    log.info(f"Businesses with 1-5: {buckets['1-5']}")
    log.info(f"Businesses with 6-10: {buckets['6-10']}")
    log.info(f"Businesses with 11-20: {buckets['11-20']}")
    log.info(f"Businesses with 21-50: {buckets['21-50']}")
    log.info(f"Businesses with 50+: {buckets['50+']}")
    log.info(f"\n1-star: {star_counts[1]}")
    log.info(f"2-star: {star_counts[2]}")
    log.info(f"3-star: {star_counts[3]}")
    log.info(f"4-star: {star_counts[4]}")
    log.info(f"5-star: {star_counts[5]}")
    log.info("=" * 50)


if __name__ == "__main__":
    main()
