import os
import time
import requests
from bs4 import BeautifulSoup
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DELAY   = 1.2
TIMEOUT = 15

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Each entry is (url, char_limit) — use None to take full page.
# Newsletter pages are long so capped to ~40K each.

SOURCES = {
    # iitj_main → main website pages
    "iitj_main": [
        ("https://iitj.ac.in/", None),
        ("https://iitj.ac.in/default.php", None),
        ("https://iitj.ac.in/aiot-fab-facility/en/aiot-fab-facility", None),
        ("https://iitj.ac.in/es/en/engineering-science", None),
        ("https://iitj.ac.in/health-center/en/health-center", None),
        ("https://iitj.ac.in/main/en/why-pursue-a-career-@-iit-jodhpur", None),
        ("https://iitj.ac.in/office-of-director/en/office-of-director", None),
    ],
    # academic_regulations
    "academic_regulations": [
        ("https://iitj.ac.in/main/en/web-policy", None),
        ("https://iitj.ac.in/office-of-administration/en/office-of-administration", None),
        ("https://iitj.ac.in/office-of-executive-education/en/office-of-executive-education", None),
        ("https://iitj.ac.in/anti-sexual-harassment-policy/en/anti-sexual-harassment-policy", None),
        ("https://iitj.ac.in/admission-postgraduate-programs/en/Admission-to-Postgraduate-Programs", None),
    ],
    # iitj_newsletter → techscape newsletters
    "iitj_newsletter": [
        ("https://iitj.ac.in/techscape/en/Techscape", None),
        ("https://iitj.ac.in/techscape/en/Information-for-Authors", None),
        ("https://iitj.ac.in/techscape/en/editorial-board", None),
        ("https://old.iitj.ac.in/techscape/vol01/issue01", 40000),
        ("https://old.iitj.ac.in/techscape/vol01/issue02", 40000),
    ],
    # iitj_students → programs & announcements
    "iitj_students": [
        ("https://iitj.ac.in/office-of-students/en/office-of-students", None),
        ("https://iitj.ac.in/office-of-students/en/campus-life", None),
        ("https://iitj.ac.in/office-of-students/en/scholarships", None),
        ("https://iitj.ac.in/office-of-students/en/verification", None),
        ("https://iitj.ac.in/office-of-students/en/Facilities", None),
        ("https://iitj.ac.in/office-of-students/en/Academics", None),
        ("https://iitj.ac.in/office-of-students/en/Student-Life-@-IIT-Jodhpur", None),
    ],
    # iitj_faculty → faculty profiles
    "iitj_faculty": [
        ("https://iitj.ac.in/main/en/faculty-members", None),
        ("https://iitj.ac.in/People/List?dept=computer-science-engineering&c=1c8346b0-07a4-401e-bce0-7f571bb4fabd", None),
        ("https://iitj.ac.in/People/List?dept=chemistry&c=1c8346b0-07a4-401e-bce0-7f571bb4fabd", None),
        ("https://iitj.ac.in/People/List?dept=bioscience-bioengineering&c=1c8346b0-07a4-401e-bce0-7f571bb4fabd", None),
        ("https://iitj.ac.in/People/List?dept=civil-and-infrastructure-engineering&c=1c8346b0-07a4-401e-bce0-7f571bb4fabd", None),
    ],
}

# Fetches HTML content from a URL with error handling and basic status reporting
def fetch(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, verify=False, allow_redirects=True)
        r.raise_for_status()
        return r.text
    except requests.exceptions.RequestException as e:
        msg = str(e)
        if "NameResolution" in msg or "nodename" in msg: msg = "DNS failure"
        elif "404" in msg: msg = "404 Not Found"
        elif "403" in msg: msg = "403 Forbidden"
        else: msg = msg[:55]
        print(f"    [warn] {msg}")
        return None

# Cleans HTML and extracts readable English text by removing unwanted elements
def get_text(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "nav", "footer", "header",
                               "form", "iframe", "noscript", "button", "aside"]):
        tag.decompose()
    for pat in ["navbar", "menu", "sidebar", "footer", "breadcrumb",
                "social", "cookie", "popup", "banner", "carousel", "search"]:
        for el in soup.find_all(class_=lambda x: x and any(pat in c.lower() for c in x)):
            el.decompose()
        for el in soup.find_all(id=lambda x: x and pat in x.lower()):
            el.decompose()
    # keep only ASCII lines to strip Hindi and other non-English text
    lines = []
    for line in soup.get_text(separator="\n", strip=True).splitlines():
        if line.strip() and all(ord(c) < 128 for c in line):
            lines.append(line.strip())
    return "\n".join(lines)

# Scrapes all sources, saves text files, and prints a summary of collected data
def scrape(output_dir="data/raw"):
    os.makedirs(output_dir, exist_ok=True)
    summary = {}

    print("=" * 55)
    print("  IIT JODHPUR SCRAPER")
    print("=" * 55)

    for source, url_list in SOURCES.items():
        print(f"\n--- {source} ({len(url_list)} pages) ---")
        pages = []

        for url, char_limit in url_list:
            print(f"  fetching: {url}")
            html = fetch(url)
            if not html:
                time.sleep(DELAY)
                continue
            text = get_text(html)
            # truncate if a char limit is set (used for large newsletter issues)
            if char_limit and len(text) > char_limit:
                text = text[:char_limit]
                print(f"    → {len(text):,} chars (truncated to {char_limit:,})")
            else:
                print(f"    → {len(text):,} chars")
            pages.append((url, text))
            time.sleep(DELAY)

        out_path = os.path.join(output_dir, f"{source}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for url, text in pages:
                f.write(f"\n{'='*50}\n# {url}\n{'='*50}\n{text}\n")

        chars = sum(len(t) for _, t in pages)
        print(f"  saved: {len(pages)} pages | {chars:,} chars")
        summary[source] = {"pages": len(pages), "chars": chars}

    print("\n" + "=" * 55)
    print(f"  {'Source':<26} {'Pages':>5}  {'Chars':>10}")
    print(f"  {'-'*44}")
    tp = tc = 0
    for src, info in summary.items():
        print(f"  {src:<26} {info['pages']:>5}  {info['chars']:>10,}")
        tp += info["pages"]
        tc += info["chars"]
    print(f"  {'─'*44}")
    print(f"  {'TOTAL':<26} {tp:>5}  {tc:>10,}")


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    scrape(output_dir=os.path.join(base, "data", "raw"))