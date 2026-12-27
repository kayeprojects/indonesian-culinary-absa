"""
Culinary Review Data Collector  v2
====================================
Fixes from diagnostic:
  - Best-name-match result selection from search results
  - Correct Ulasan tab click (role='tab', text='Ulasan')
  - Correct review selectors: .jftiEf, .d4r55, .kvMYJc, .rsqaWe, .wiI7pd
  - Robust scroll of reviews container

Raw data only -- no cleaning, no preprocessing, no sentiment labels.

Requirements:
    pip install requests beautifulsoup4 lxml playwright
    playwright install chromium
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
    print("[WARN] Install playwright: pip install playwright && playwright install chromium")

# ── Config ─────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
KML_FILE      = os.path.join(ROOT, "data", "raw", "Culinary Map by @yuwonooktav (2).kml")
OUTPUT_CSV    = os.path.join(ROOT, "data", "raw", "culinary_reviews_raw.csv")
LOG_CSV       = os.path.join(ROOT, "logs", "collection_log.csv")
PROGRESS_FILE = os.path.join(ROOT, "logs", "collection_progress.json")
LOG_FILE      = os.path.join(ROOT, "logs", "collection.log")

MIN_DELAY   = 2.0
MAX_DELAY   = 4.5
MAX_RETRIES = 3
SAVE_EVERY  = 20
MAX_SCROLLS = 25   # scroll rounds in reviews panel

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ── Column schemas ───────────────────────────────────────────────────────────
REVIEW_COLS = [
    "review_id", "place_id", "place_name", "category", "address",
    "latitude", "longitude", "rating", "review_text", "review_date",
    "source", "reviewer_name", "review_language", "google_maps_url",
]
LOG_COLS = ["place_id", "place_name", "status", "reviews_collected", "error"]


# ════════════════════════════════════════════════════════════
# KML PARSER
# ════════════════════════════════════════════════════════════

def strip_cdata(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<!\[CDATA\[", "", text)
    text = re.sub(r"\]\]>", "", text)
    if BS4_AVAILABLE:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    else:
        text = re.sub(r"<[^>]+>", " ", text)
    return text.strip()


def parse_kml(filepath: str) -> list:
    log.info(f"Parsing KML: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    content = re.sub(r'\s+xmlns="[^"]+"', "", content)
    root = ET.fromstring(content)
    doc = root.find("Document") or root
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
                "description": description, "google_maps_url": gmaps_url, "address": "",
            })

    log.info(f"Total parsed: {len(places)}")
    return places


# ════════════════════════════════════════════════════════════
# NAME MATCHING  (pick best search result)
# ════════════════════════════════════════════════════════════

def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def name_score(kml_name: str, candidate: str) -> float:
    """Score 0..1 how well candidate matches kml_name."""
    k = normalize(kml_name)
    c = normalize(candidate)
    if not k or not c:
        return 0.0
    # Exact match
    if k == c:
        return 1.0
    # One is substring of the other
    if k in c:
        return 0.9
    if c in k:
        return 0.85
    # Word overlap
    k_words = set(k.split())
    c_words = set(c.split())
    if not k_words:
        return 0.0
    overlap = len(k_words & c_words) / len(k_words)
    return overlap


def best_result_index(kml_name: str, candidates: list) -> int:
    """Return index of best-matching candidate label."""
    if not candidates:
        return 0
    scores = [name_score(kml_name, c) for c in candidates]
    best = max(range(len(scores)), key=lambda i: scores[i])
    log.debug(f"  Name match: KML='{kml_name}' | best='{candidates[best]}' score={scores[best]:.2f}")
    return best


# ════════════════════════════════════════════════════════════
# UTILITIES
# ════════════════════════════════════════════════════════════

def detect_language(text: str) -> str:
    if not text:
        return ""
    id_words = ["yang","dan","di","ini","itu","tidak","sangat","enak","bagus",
                "banget","juga","sudah","dengan","dari","untuk","saya","aku",
                "bisa","ada","tempatnya","makanannya","pelayanannya"]
    lower = text.lower()
    if sum(1 for w in id_words if re.search(r"\b" + w + r"\b", lower)) >= 2:
        return "id"
    en_words = ["the","and","is","are","was","good","great","food","place",
                "nice","very","but","this","here"]
    if sum(1 for w in en_words if re.search(r"\b" + w + r"\b", lower)) >= 2:
        return "en"
    return "unknown"


def make_review_id(place_id: str, reviewer: str, text: str) -> str:
    src = f"{place_id}|{reviewer}|{text[:60]}".encode("utf-8")
    return "RV" + hashlib.md5(src).hexdigest()[:12].upper()


def random_delay(a=None, b=None):
    time.sleep(random.uniform(a or MIN_DELAY, b or MAX_DELAY))


# ════════════════════════════════════════════════════════════
# SCRAPER
# ════════════════════════════════════════════════════════════

class GoogleMapsReviewScraper:

    def __init__(self, headless=True):
        self._pw = self._browser = self._ctx = self._page = None
        self.headless = headless

    # ── Lifecycle ───────────────────────────────────────────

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
        # Reduce load time: block images and fonts
        self._page.route("**/*.{png,jpg,jpeg,gif,webp,woff,woff2,ttf}", lambda r: r.abort())
        log.info("Browser started (headless=%s)", self.headless)

    def stop(self):
        try:
            self._browser and self._browser.close()
            self._pw and self._pw.stop()
        except Exception:
            pass
        log.info("Browser stopped")

    def _goto(self, url: str, timeout: int = 30000) -> bool:
        try:
            self._page.goto(url, timeout=timeout, wait_until="domcontentloaded")
            return True
        except PlaywrightTimeout:
            log.warning("  Timeout: %s", url[:80])
            return False
        except Exception as e:
            log.warning("  Nav error: %s", e)
            return False

    # ── Search & resolve ────────────────────────────────────

    def search_and_open_place(self, name: str, lat, lon) -> str | None:
        """
        Search Google Maps, pick best-matching result, click it.
        Returns the final URL of the place page, or None.
        """
        encoded = urllib.parse.quote(name)
        if lat and lon:
            url = (f"https://www.google.com/maps/search/?api=1"
                   f"&query={encoded}&center={lat},{lon}")
        else:
            url = f"https://www.google.com/maps/search/?api=1&query={encoded}"

        if not self._goto(url):
            return None
        random_delay(2.5, 4.0)

        # Already on a single place page?
        if "/maps/place/" in self._page.url:
            return self._page.url

        # Get result cards
        cards = self._page.query_selector_all(".hfpxzc")
        if not cards:
            log.debug("  No result cards found")
            return None

        # Get labels for name matching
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
        log.debug(f"  Clicking result [{best_idx}]: {labels[best_idx][:60]!r}")

        try:
            cards[best_idx].click()
        except Exception as e:
            log.warning(f"  Click failed: {e}")
            return None

        random_delay(3.0, 4.5)

        # Wait for place panel h1 to appear and have text
        try:
            self._page.wait_for_selector("h1.DUwDvf", timeout=10000)
        except PlaywrightTimeout:
            pass

        final_url = self._page.url
        if "/maps/place/" not in final_url:
            log.debug(f"  Didn't land on place page: {final_url[:80]}")
            return None
        return final_url

    def get_address(self) -> str:
        for sel in ["[data-item-id='address']",
                    "button[data-item-id='address']",
                    "[aria-label*='Address']", "[aria-label*='Alamat']"]:
            try:
                el = self._page.query_selector(sel)
                if el:
                    txt = el.inner_text().strip()
                    if txt:
                        return txt
            except Exception:
                pass
        return ""

    # ── Reviews tab ─────────────────────────────────────────

    def click_reviews_tab(self) -> bool:
        """Click the 'Ulasan'/'Reviews' tab — not info buttons."""
        # Strategy 1: role='tab' with exact text 'Ulasan' or 'Reviews'
        try:
            tabs = self._page.query_selector_all("[role='tab']")
            for tab in tabs:
                try:
                    txt = tab.inner_text().strip().lower()
                    if txt in ("ulasan", "reviews", "review"):
                        log.debug(f"  Clicking tab: {txt!r}")
                        tab.click()
                        random_delay(2.0, 3.5)
                        return True
                except Exception:
                    pass
        except Exception:
            pass

        # Strategy 2: data-tab-index button
        try:
            tabs = self._page.query_selector_all("[data-tab-index]")
            for tab in tabs:
                try:
                    txt = tab.inner_text().strip().lower()
                    if txt in ("ulasan", "reviews"):
                        tab.click()
                        random_delay(2.0, 3.5)
                        return True
                except Exception:
                    pass
        except Exception:
            pass

        # Strategy 3: button aria-label exactly about Ulasan (not 'Tulis ulasan')
        try:
            buttons = self._page.query_selector_all("button[aria-label*='Ulasan']")
            for btn in buttons:
                lbl = btn.get_attribute("aria-label") or ""
                # Must start with 'Ulasan untuk' — the tab
                if lbl.startswith("Ulasan untuk") or lbl.startswith("Reviews for"):
                    btn.click()
                    random_delay(2.0, 3.5)
                    return True
        except Exception:
            pass

        return False

    # ── Expand & scroll ─────────────────────────────────────

    def expand_reviews(self):
        """Click 'Selengkapnya'/'More' buttons to expand truncated text."""
        try:
            more_btns = self._page.query_selector_all(
                "button.w8nwRe, button[jsaction*='pane.review.expandReview']"
            )
            for btn in more_btns:
                try:
                    btn.click()
                    time.sleep(0.2)
                except Exception:
                    pass
        except Exception:
            pass

    def scroll_reviews(self) -> int:
        """Scroll the reviews panel to load more. Returns number of scrolls done."""
        # Find the scrollable container (the reviews panel)
        container = None
        for sel in [
            ".m6QErb[aria-label*='Ulasan']",
            ".m6QErb[aria-label*='Reviews']",
            ".DxyBCb",
            # fallback: largest m6QErb
        ]:
            try:
                c = self._page.query_selector(sel)
                if c:
                    container = c
                    break
            except Exception:
                pass

        if not container:
            # Try to pick the m6QErb that contains review cards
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

        scrolled = 0
        prev_count = 0
        for i in range(MAX_SCROLLS):
            if container:
                try:
                    self._page.evaluate("(el) => el.scrollBy(0, 2000)", container)
                except Exception:
                    self._page.evaluate("window.scrollBy(0, 2000)")
            else:
                self._page.evaluate("window.scrollBy(0, 2000)")

            random_delay(1.8, 3.0)

            # Count review cards to detect when loading stopped
            try:
                count = len(self._page.query_selector_all(".jftiEf, .GHT2ce, [data-review-id]"))
                if count == prev_count and i > 3:
                    log.debug(f"  Scroll stopped at {i} ({count} cards)")
                    break
                prev_count = count
            except Exception:
                pass
            scrolled = i + 1

        return scrolled

    # ── Extract ──────────────────────────────────────────────

    def extract_reviews(self, place_id, place_name, category,
                         address, lat, lon, gmaps_url) -> list:
        reviews = []
        seen = set()

        self.expand_reviews()

        try:
            cards = self._page.query_selector_all(".jftiEf, .GHT2ce, [data-review-id]")
        except Exception:
            return reviews

        log.debug(f"  Review cards found: {len(cards)}")

        for card in cards:
            try:
                rv = self._extract_one(card, place_id, place_name, category,
                                        address, lat, lon, gmaps_url)
                if rv and rv["review_id"] not in seen:
                    seen.add(rv["review_id"])
                    reviews.append(rv)
            except Exception as e:
                log.debug(f"  Card error: {e}")

        return reviews

    def _extract_one(self, card, place_id, place_name, category,
                      address, lat, lon, gmaps_url) -> dict | None:
        # ── Reviewer name ──
        reviewer = ""
        try:
            el = card.query_selector(".d4r55")
            if el:
                reviewer = el.inner_text().strip()
        except Exception:
            pass

        # ── Rating ──
        rating = None
        # Try aria-label on kvMYJc or a parent role=img
        for sel in [
            ".kvMYJc[aria-label]",
            "span[role='img'][aria-label*='bintang']",
            "span[role='img'][aria-label*='star']",
            "[aria-label*='bintang']",
            "[aria-label*='star']",
        ]:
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

        # Fallback: count star icon characters (filled star = \ue838)
        if rating is None:
            try:
                el = card.query_selector(".kvMYJc")
                if el:
                    txt = el.inner_text()
                    filled = txt.count("\ue838")  # filled star icon
                    if filled > 0:
                        rating = filled
            except Exception:
                pass

        # ── Review text ──
        review_text = ""
        try:
            el = card.query_selector(".wiI7pd")
            if el:
                review_text = el.inner_text().strip()
        except Exception:
            pass

        # ── Date ──
        review_date = ""
        try:
            el = card.query_selector(".rsqaWe")
            if el:
                review_date = el.inner_text().strip()
        except Exception:
            pass

        # Skip cards with nothing useful
        if not review_text and rating is None:
            return None

        lang = detect_language(review_text)
        review_id = make_review_id(place_id, reviewer, review_text)

        return {
            "review_id":       review_id,
            "place_id":        place_id,
            "place_name":      place_name,
            "category":        category,
            "address":         address,
            "latitude":        lat if lat is not None else "",
            "longitude":       lon if lon is not None else "",
            "rating":          rating if rating is not None else "",
            "review_text":     review_text,
            "review_date":     review_date,
            "source":          "Google Maps",
            "reviewer_name":   reviewer,
            "review_language": lang,
            "google_maps_url": gmaps_url,
        }

    # ── Full collection flow ─────────────────────────────────

    def collect(self, place: dict) -> tuple:
        """Returns (reviews_list, status_str, error_str)."""
        name  = place["place_name"]
        lat   = place["latitude"]
        lon   = place["longitude"]
        cat   = place["category"]
        pid   = place["place_id"]
        g_url = place.get("google_maps_url", "")

        log.info(f"[{pid}] {name}")

        # Navigate to place
        if g_url and "google.com/maps/place/" in g_url:
            ok = self._goto(g_url)
            if not ok:
                return [], "failed", "Direct URL navigation failed"
            random_delay(2.5, 4.0)
            try:
                self._page.wait_for_selector("h1.DUwDvf", timeout=8000)
            except PlaywrightTimeout:
                pass
            final_url = self._page.url
        else:
            final_url = self.search_and_open_place(name, lat, lon)
            if not final_url:
                return [], "unresolved", "No matching place found on Google Maps"

        address = self.get_address()

        # Click reviews tab
        found_tab = self.click_reviews_tab()
        if not found_tab:
            log.debug("  Could not find reviews tab")

        random_delay(1.5, 2.5)

        # Scroll to load reviews
        self.scroll_reviews()

        # Extract
        reviews = self.extract_reviews(pid, name, cat, address, lat, lon, final_url)

        if not reviews:
            # Check if business exists (h1 present)
            try:
                h1 = self._page.query_selector("h1.DUwDvf")
                resolved_name = h1.inner_text().strip() if h1 else ""
            except Exception:
                resolved_name = ""

            if resolved_name:
                return [], "no_reviews", ""
            else:
                return [], "unresolved", "Place page did not load"

        log.info(f"  + {len(reviews)} reviews")
        return reviews, "success", ""


# ════════════════════════════════════════════════════════════
# PROGRESS / CSV
# ════════════════════════════════════════════════════════════

def load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"processed_ids": [], "total_reviews": 0}


def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def init_csv(path: str, cols: list):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=cols, extrasaction="ignore").writeheader()
        log.info(f"Created: {path}")


def append_reviews(rows: list):
    if not rows:
        return
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS, extrasaction="ignore")
        for r in rows:
            w.writerow(r)


def append_log(entry: dict):
    with open(LOG_CSV, "a", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore").writerow(entry)


# ════════════════════════════════════════════════════════════
# STATS
# ════════════════════════════════════════════════════════════

def print_stats(places: list):
    log.info("\n" + "=" * 60)
    log.info("FINAL STATISTICS")
    log.info("=" * 60)
    log.info(f"Total KML locations: {len(places)}")

    status_counts, biz_counts = {}, {}
    if os.path.exists(LOG_CSV):
        with open(LOG_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                s = row.get("status", "unknown")
                status_counts[s] = status_counts.get(s, 0) + 1
                biz_counts[row["place_id"]] = int(row.get("reviews_collected") or 0)

    resolved = sum(status_counts.get(s, 0) for s in ("success", "partial", "no_reviews"))
    failed   = sum(status_counts.get(s, 0) for s in ("unresolved", "failed"))
    log.info(f"Successfully resolved: {resolved}")
    log.info(f"Unresolved / failed:   {failed}")

    total_reviews, unique_biz, star_counts = 0, set(), {i: 0 for i in range(1, 6)}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                total_reviews += 1
                unique_biz.add(row.get("place_id", ""))
                try:
                    r = int(float(row.get("rating") or 0))
                    if 1 <= r <= 5:
                        star_counts[r] += 1
                except Exception:
                    pass

    log.info(f"\nTotal raw reviews:            {total_reviews}")
    log.info(f"Unique businesses with reviews: {len(unique_biz)}")
    if unique_biz:
        log.info(f"Average reviews / business:   {total_reviews / len(unique_biz):.1f}")
    counts = sorted(biz_counts.values())
    if counts:
        log.info(f"Median reviews / business:    {counts[len(counts)//2]}")

    log.info("\nRating distribution:")
    for s in range(1, 6):
        log.info(f"  {s}-star: {star_counts[s]}")

    log.info("\nBusinesses by review count:")
    buckets = {"0": 0, "1-5": 0, "6-10": 0, "11-20": 0, "21-50": 0, "50+": 0}
    for cnt in biz_counts.values():
        if   cnt == 0:   buckets["0"]     += 1
        elif cnt <= 5:   buckets["1-5"]   += 1
        elif cnt <= 10:  buckets["6-10"]  += 1
        elif cnt <= 20:  buckets["11-20"] += 1
        elif cnt <= 50:  buckets["21-50"] += 1
        else:            buckets["50+"]   += 1
    for k, v in buckets.items():
        log.info(f"  {k} reviews: {v} businesses")

    log.info("\n" + "=" * 60)
    log.info(f"Final dataset:          {OUTPUT_CSV}")
    log.info(f"Rows:                   {total_reviews}")
    log.info(f"Columns:                {len(REVIEW_COLS)}")
    log.info(f"Businesses represented: {len(unique_biz)}")
    log.info(f"Total reviews collected:{total_reviews}")
    log.info("=" * 60 + "\n")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    log.info("=" * 60)
    log.info("Culinary Review Collector v2 — Starting")
    log.info(f"Time: {datetime.now().isoformat()}")
    log.info("=" * 60)

    if not PLAYWRIGHT_AVAILABLE:
        log.error("Playwright missing. Run: pip install playwright && playwright install chromium")
        sys.exit(1)

    places = parse_kml(KML_FILE)

    init_csv(OUTPUT_CSV, REVIEW_COLS)
    init_csv(LOG_CSV, LOG_COLS)

    progress = load_progress()
    processed = set(progress.get("processed_ids", []))
    total_so_far = progress.get("total_reviews", 0)

    remaining = [p for p in places if p["place_id"] not in processed]
    log.info(f"To process: {len(remaining)} / {len(places)}  (already done: {len(processed)})")

    if not remaining:
        log.info("All done! Generating stats...")
        print_stats(places)
        return

    scraper = GoogleMapsReviewScraper(headless=True)
    scraper.start()

    try:
        for i, place in enumerate(remaining, 1):
            pid  = place["place_id"]
            name = place["place_name"]
            log.info(f"-- [{i}/{len(remaining)}] {name}")

            reviews, status, error = [], "failed", ""

            for attempt in range(MAX_RETRIES):
                try:
                    reviews, status, error = scraper.collect(place)
                    break
                except Exception as e:
                    error = str(e)
                    log.warning(f"  Attempt {attempt+1} error: {e}")
                    random_delay(4, 7)
                    if attempt == MAX_RETRIES - 1:
                        status = "failed"

            if reviews:
                append_reviews(reviews)
                total_so_far += len(reviews)
                log.info(f"  ok {len(reviews)} reviews | total={total_so_far}")
            else:
                log.info(f"  x {status}: {error}")

            append_log({
                "place_id":          pid,
                "place_name":        name,
                "status":            status,
                "reviews_collected": len(reviews),
                "error":             error,
            })

            processed.add(pid)
            progress["processed_ids"] = list(processed)
            progress["total_reviews"]  = total_so_far

            if i % SAVE_EVERY == 0:
                save_progress(progress)
                log.info(f"  [checkpoint] saved ({len(processed)} done)")

            random_delay()

    except KeyboardInterrupt:
        log.info("Interrupted — saving progress...")
    finally:
        save_progress(progress)
        scraper.stop()

    print_stats(places)


if __name__ == "__main__":
    main()
