"""Step 1: turn Service-Public XML files into small text chunks.

Run:  python -m app.ingest data/sample
      python -m app.ingest data/raw/your-download.zip
"""

import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

CHUNKS_FILE = Path("data/chunks.jsonl")
PAGE_URL = "https://www.service-public.gouv.fr/particuliers/vosdroits/"
MAX_WORDS = 180


def tag_name(element):
    """'{http://...}title' -> 'title'"""
    return element.tag.split("}")[-1]


def clean_text(element):
    """Join all the text inside an element and remove extra spaces."""
    return " ".join("".join(element.itertext()).split())


def split_words(text, max_words=MAX_WORDS):
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def parse_page(xml_bytes):
    """Return the list of chunks found in one XML page."""
    root = ElementTree.fromstring(xml_bytes)
    page_id = root.get("ID", "")
    if tag_name(root) != "Publication" or not page_id.startswith("F"):
        return []  # menus, indexes and other files are not information pages

    title = next((clean_text(e) for e in root.iter() if tag_name(e) == "title"), page_id)
    paragraphs = [clean_text(e) for e in root.iter() if tag_name(e) == "Paragraphe"]
    text = " ".join(p for p in paragraphs if p)

    return [
        {
            "chunk_id": f"{page_id}-{number}",
            "page_id": page_id,
            "title": title,
            "url": PAGE_URL + page_id,
            "text": part,
        }
        for number, part in enumerate(split_words(text))
    ]


def read_xml_files(source):
    """Yield the content of each XML file in a folder or a zip."""
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".xml"):
                    yield name, archive.read(name)
    else:
        for path in sorted(source.glob("**/*.xml")):
            yield str(path), path.read_bytes()


def build_chunks(source):
    chunks, seen = [], set()
    for name, content in read_xml_files(source):
        try:
            page_chunks = parse_page(content)
        except ElementTree.ParseError as error:
            print(f"Skipped {name}: {error}")
            continue
        for chunk in page_chunks:
            if chunk["chunk_id"] not in seen:
                seen.add(chunk["chunk_id"])
                chunks.append(chunk)
    return chunks


def save_chunks(chunks, path=CHUNKS_FILE):
    with open(path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def load_chunks(path=CHUNKS_FILE):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m app.ingest <folder or zip>")
    result = build_chunks(sys.argv[1])
    if not result:
        sys.exit("No pages found. Open one XML file and compare its tags with parse_page().")
    save_chunks(result)
    pages = len({c["page_id"] for c in result})
    print(f"Saved {len(result)} chunks from {pages} pages to {CHUNKS_FILE}")
