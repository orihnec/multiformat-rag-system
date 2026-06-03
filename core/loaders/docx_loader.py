import os
from typing import List
from langchain_core.documents import Document
from core.loaders.base import BaseLoader


class DocxLoader(BaseLoader):
    def __init__(self, extract_tables: bool = True):
        super().__init__()
        self.extract_tables = extract_tables

    def load(self, file_path: str) -> List[Document]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in (".docx", ".doc"):
            raise ValueError(f"DocxLoader only supports .docx/.doc files, got {ext}")

        documents = []

        try:
            documents = self._load_with_unstructured(file_path)
            if documents:
                return documents
        except Exception:
            pass

        try:
            documents = self._load_with_python_docx(file_path)
            return documents
        except Exception:
            pass

        return []

    def _load_with_unstructured(self, file_path: str) -> List[Document]:
        from unstructured.partition.docx import partition_docx

        elements = partition_docx(filename=file_path)
        documents = []
        for el in elements:
            text = str(el)
            meta = self._build_metadata(
                file_path, "docx",
                element_type=getattr(el, "category", "text"),
                title=getattr(el, "category", ""),
            )
            doc = self._wrap_document(text, meta)
            if doc:
                documents.append(doc)
        return documents

    def _load_with_python_docx(self, file_path: str) -> List[Document]:
        from docx import Document as DocxDoc
        documents = []
        doc = DocxDoc(file_path)

        all_paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                all_paragraphs.append(para.text.strip())

        if all_paragraphs:
            full_text = "\n\n".join(all_paragraphs)
            meta = self._build_metadata(file_path, "docx", element_type="paragraph")
            d = self._wrap_document(full_text, meta)
            if d:
                documents.append(d)

        if self.extract_tables:
            for i, table in enumerate(doc.tables):
                rows = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    rows.append(" | ".join(cells))
                if rows:
                    table_text = "\n".join(rows)
                    meta = self._build_metadata(file_path, "docx", element_type="table", table_index=i)
                    d = self._wrap_document(table_text, meta)
                    if d:
                        documents.append(d)
        return documents
