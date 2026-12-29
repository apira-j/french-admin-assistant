"""Step 1: turn Service-Public XML files into small text chunks.

Run:  python -m app.ingest data/sample
      python -m app.ingest data/raw/vosdroits-latest.zip --students

--students keeps only the pages whose title is about student life (see TOPICS).
"""

import argparse
import gzip
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree

CHUNKS_FILE = Path("data/chunks.jsonl")
EXTRA_FOLDER = Path("data/extra")  # short guides written by hand, for topics missing from the data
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


# Parts of the XML that contain the real content of a page.
CONTENT = {"Introduction", "Texte", "ListeSituations", "Avertissement", "Conclusion"}
# Parts that have a heading we want to keep, such as "After 1 year" or "Your request is refused".
SECTIONS = {"Situation", "Chapitre", "SousChapitre", "Cas"}
# Inside the content, these only repeat contact details or links.
SKIP = {"OuSAdresser", "Reference", "Definition", "Image"}

# Title words for --students, without accents.
TOPICS = set(
    "etudiant etudiante etudiants etranger etrangere etrangers sejour visa logement loyer locataire "
    "bail colocation apl garant caution stage stagiaire apprentissage apprenti alternance permis "
    "vitale mutuelle bourse crous universite diplome impot impots smic passeport pacs bancaire "
    "nationalite naturalisation regroupement naissance traduction traducteur sociale "
    "hebergement precarite".split()
)


def is_for_students(title):
    plain = unicodedata.normalize("NFD", title.lower())
    plain = "".join(c for c in plain if unicodedata.category(c) != "Mn")
    return bool(TOPICS & set(re.findall(r"[a-z]+", plain)))


def collect_sections(element, headings, sections):
    """Walk through the page and store each text under its headings.

    sections is a dict: ("After 1 year", "Documents to provide") -> ["text", "text"]
    """
    name = tag_name(element)
    if name in SKIP:
        return
    if name in SECTIONS:
        title = next((clean_text(c) for c in element if tag_name(c) == "Titre"), "")
        headings = (*headings, title) if title else headings
    if name == "ServiceEnLigne":
        title = next((clean_text(c) for c in element if tag_name(c) == "Titre"), "")
        sections.setdefault(headings, []).append(f"Service en ligne : {title} {element.get('URL', '')}".strip())
        return
    if name == "Paragraphe":
        text = clean_text(element)
        if text not in headings:  # some headings are written twice in the XML
            sections.setdefault(headings, []).append(text)
        return
    for child in element:
        if not (name in SECTIONS and tag_name(child) == "Titre"):
            collect_sections(child, headings, sections)


def parse_page(xml_bytes):
    """Return the list of chunks found in one XML page. A chunk never mixes two sections."""
    root = ElementTree.fromstring(xml_bytes)
    page_id = root.get("ID", "")
    if tag_name(root) != "Publication" or not page_id.startswith("F"):
        return []  # menus, indexes and other files are not information pages

    title = next((clean_text(e) for e in root.iter() if tag_name(e) == "title"), page_id)
    sections = {}
    for child in root:
        if tag_name(child) in CONTENT:
            collect_sections(child, (), sections)

    situations = {
        clean_text(child)
        for element in root.iter()
        if tag_name(element) == "Situation"
        for child in element
        if tag_name(child) == "Titre"
    }
    texts = {}  # text -> situation. A dict also removes repeated texts.
    for headings, paragraphs in sections.items():
        situation = headings[0] if headings and headings[0] in situations else ""
        for part in split_words(" ".join(paragraphs)):
            text = f"{' > '.join(headings)} : {part}" if headings else part
            texts.setdefault(text, situation)

    url = root.get("spUrl") or PAGE_URL + page_id
    return [
        {
            "chunk_id": f"{page_id}-{number}",
            "page_id": page_id,
            "title": title,
            "url": url,
            "situation": situation,
            "text": text,
        }
        for number, (text, situation) in enumerate(texts.items())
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


def build_chunks(source, students_only=False):
    chunks, seen = [], set()
    for name, content in read_xml_files(source):
        try:
            page_chunks = parse_page(content)
        except ElementTree.ParseError as error:
            print(f"Skipped {name}: {error}")
            continue
        if students_only and page_chunks and not is_for_students(page_chunks[0]["title"]):
            continue
        for chunk in page_chunks:
            if chunk["chunk_id"] not in seen:
                seen.add(chunk["chunk_id"])
                chunks.append(chunk)
    return chunks


def load_extra(folder=EXTRA_FOLDER):
    """Read the guides in data/extra. Their page numbers start with A instead of F."""
    chunks = []
    for path in sorted(Path(folder).glob("*.json")):
        guide = json.loads(path.read_text(encoding="utf-8"))
        for number, section in enumerate(guide["sections"]):
            chunks.append(
                {
                    "chunk_id": f"{guide['id']}-{number}",
                    "page_id": guide["id"],
                    "title": guide["title"],
                    "url": section["url"],
                    "situation": "",
                    "text": f"{section['heading']} : {section['text']}",
                }
            )
    return chunks


def save_chunks(chunks, path=CHUNKS_FILE):
    lines = "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks)
    Path(path).write_text(lines, encoding="utf-8")
    # A compressed copy, small enough to commit so the online demo has the data.
    with gzip.open(Path(str(path) + ".gz"), "wt", encoding="utf-8") as file:
        file.write(lines)


def load_chunks(path=CHUNKS_FILE):
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        with gzip.open(Path(str(path) + ".gz"), "rt", encoding="utf-8") as file:
            return [json.loads(line) for line in file]
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="a folder or a zip file")
    parser.add_argument("--students", action="store_true", help="keep only student-related pages")
    args = parser.parse_args()

    result = build_chunks(args.source, args.students)
    if not result:
        sys.exit("No pages found. Open one XML file and compare its tags with parse_page().")
    result += load_extra()
    save_chunks(result)
    pages = len({c["page_id"] for c in result})
    print(f"Saved {len(result)} chunks from {pages} pages to {CHUNKS_FILE}")
