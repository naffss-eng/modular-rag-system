import re
import os
from pypdf import PdfReader

def get_document_id(file_path):
    """Generates a unique document ID based on the filename without extension."""
    return os.path.splitext(os.path.basename(file_path))[0]

def chunk_txt_file(file_path):
    """Chunks a TXT file by SECTION headers and returns metadata-enriched chunks."""
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return []

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    doc_id = get_document_id(file_path)
    source = os.path.basename(file_path)

    # Split by SECTION or Markdown headers
    sections = re.split(r'\n(?=SECTION \d+:|# \d+\.|\d+\.\s+[A-Z])', content)
    first_char = sections[0].strip()
    if not (first_char.startswith("SECTION") or first_char.startswith("#") or re.match(r'^\d+\.', first_char)):
        first_section = sections.pop(0)
        if first_section.strip():
            sections.insert(0, first_section)

    chunks = []
    for i, section_text in enumerate(sections):
        section_text = section_text.strip()
        if not section_text:
            continue

        # Extract section title if available
        section_title = None
        match = re.match(r'^(SECTION \d+:[^\n]+|# \d+\.[^\n]+|\d+\.[^\n]+)', section_text)
        if match:
            section_title = match.group(1).strip()

        chunks.append({
            "chunk_id": f"{doc_id}_{i+1}",
            "text": section_text,
            "source": source,
            "document_id": doc_id,
            "page_number": 1,
            "section_title": section_title
        })

    return chunks

def chunk_pdf_file(file_path):
    """Chunks a PDF file page-by-page, parsing sections within pages if present."""
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return []

    reader = PdfReader(file_path)
    doc_id = get_document_id(file_path)
    source = os.path.basename(file_path)

    chunks = []
    chunk_index = 1

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        text = page.extract_text()
        if not text or not text.strip():
            continue

        # Split text on page by section headers to create individual chunks
        sections = re.split(r'(?=SECTION \d+:|# \d+\.|\d+\.\s+[A-Z])', text)
        for section_text in sections:
            section_text = section_text.strip()
            if not section_text:
                continue

            section_title = None
            match = re.match(r'^(SECTION \d+:[^\n]+|# \d+\.[^\n]+|\d+\.[^\n]+)', section_text)
            if match:
                section_title = match.group(1).strip()

            chunks.append({
                "chunk_id": f"{doc_id}_{chunk_index}",
                "text": section_text,
                "source": source,
                "document_id": doc_id,
                "page_number": page_num,
                "section_title": section_title
            })
            chunk_index += 1

    return chunks

def chunk_document_by_sections(file_path):
    """
    Main entry point for chunking a single document.
    Dispatches to appropriate handler based on file extension.
    """
    if file_path.lower().endswith('.pdf'):
        return chunk_pdf_file(file_path)
    else:
        return chunk_txt_file(file_path)

def ingest_directory(directory_path):
    """Ingests all .txt and .pdf files in a directory and returns their chunks."""
    all_chunks = []
    if not os.path.exists(directory_path):
        print(f"Error: Directory {directory_path} not found.")
        return all_chunks

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if os.path.isdir(file_path):
            continue

        ext = os.path.splitext(filename)[1].lower()
        if ext == '.txt':
            print(f"Ingesting TXT file: {filename}")
            all_chunks.extend(chunk_txt_file(file_path))
        elif ext == '.pdf':
            print(f"Ingesting PDF file: {filename}")
            all_chunks.extend(chunk_pdf_file(file_path))
        else:
            print(f"Skipping unsupported file: {filename}")

    return all_chunks

if __name__ == "__main__":
    data_dir = "data"
    chunks = ingest_directory(data_dir)

    print(f"\nTotal number of chunks ingested: {len(chunks)}")
    print("-" * 30)

    for chunk in chunks[:5]:
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Document ID: {chunk['document_id']}")
        print(f"Page Number: {chunk['page_number']}")
        print(f"Section Title: {chunk['section_title']}")
        preview = chunk['text'][:100].replace('\n', ' ')
        print(f"Preview: {preview}...")
        print("-" * 10)
