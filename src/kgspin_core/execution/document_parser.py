"""
Document Parser - Structured document parsing with hierarchy preservation.

This module provides document parsing that preserves section/header/paragraph
hierarchy, which is critical for context-aware entity extraction and relationship
linking.

Key capabilities:
1. Parse HTML/PDF documents using docling
2. Extract section hierarchy (h1 → h2 → h3...)
3. Map paragraphs to their parent sections
4. Provide clean text with structural metadata
"""

import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from kgspin_interface import PluginContext

    from kgspin_core.preprocessing import PreprocessorPipeline

logger = logging.getLogger(__name__)


@dataclass
class DocumentSection:
    """A section within a document (header + content)."""

    id: str  # "sec-1", "sec-1.2"
    title: str  # "Risk Factors"
    level: int  # 1 = h1, 2 = h2, etc.
    start_char: int  # Character offset start
    end_char: int  # Character offset end
    parent_id: Optional[str]  # Parent section ID
    text: str  # Content within section

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "parent_id": self.parent_id,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentSection":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            title=data["title"],
            level=data["level"],
            start_char=data["start_char"],
            end_char=data["end_char"],
            parent_id=data.get("parent_id"),
            text=data["text"],
        )


@dataclass
class DocumentParagraph:
    """A paragraph within a document section."""

    id: str  # "para-1", "para-2"
    section_id: str  # Parent section ID
    start_char: int  # Character offset start
    end_char: int  # Character offset end
    text: str  # Paragraph content

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "section_id": self.section_id,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentParagraph":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            section_id=data["section_id"],
            start_char=data["start_char"],
            end_char=data["end_char"],
            text=data["text"],
        )


@dataclass
class ParsedDocument:
    """A fully parsed document with text and structure."""

    text: str  # Full clean text
    sections: List[DocumentSection] = field(default_factory=list)
    paragraphs: List[DocumentParagraph] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Lookup caches
    _section_map: Dict[str, DocumentSection] = field(default_factory=dict, repr=False)
    _paragraph_section_map: Dict[str, List[DocumentParagraph]] = field(
        default_factory=dict, repr=False
    )

    def __post_init__(self):
        """Build lookup caches."""
        self._build_caches()

    def _build_caches(self) -> None:
        """Build lookup caches for fast access."""
        self._section_map = {s.id: s for s in self.sections}
        self._paragraph_section_map = {}
        for p in self.paragraphs:
            if p.section_id not in self._paragraph_section_map:
                self._paragraph_section_map[p.section_id] = []
            self._paragraph_section_map[p.section_id].append(p)

    def get_section(self, section_id: str) -> Optional[DocumentSection]:
        """Get section by ID."""
        return self._section_map.get(section_id)

    def get_section_paragraphs(self, section_id: str) -> List[DocumentParagraph]:
        """Get all paragraphs in a section."""
        return self._paragraph_section_map.get(section_id, [])

    def get_section_at_char(self, char_offset: int) -> Optional[DocumentSection]:
        """Get the section containing a character offset."""
        for section in self.sections:
            if section.start_char <= char_offset < section.end_char:
                return section
        return None

    def get_paragraph_at_char(self, char_offset: int) -> Optional[DocumentParagraph]:
        """Get the paragraph containing a character offset."""
        for para in self.paragraphs:
            if para.start_char <= char_offset < para.end_char:
                return para
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "sections": [s.to_dict() for s in self.sections],
            "paragraphs": [p.to_dict() for p in self.paragraphs],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParsedDocument":
        """Create from dictionary."""
        sections = [DocumentSection.from_dict(s) for s in data.get("sections", [])]
        paragraphs = [DocumentParagraph.from_dict(p) for p in data.get("paragraphs", [])]
        return cls(
            text=data["text"],
            sections=sections,
            paragraphs=paragraphs,
            metadata=data.get("metadata", {}),
        )


class DocumentParser:
    """
    Parse documents preserving section/paragraph hierarchy.

    Uses docling for structured document parsing when available,
    with fallback to regex-based parsing.
    """

    def __init__(self):
        self._docling_available = None

    def _check_docling(self) -> bool:
        """Check if docling is available."""
        if self._docling_available is None:
            import importlib.util
            self._docling_available = (
                importlib.util.find_spec("docling.document_converter") is not None
            )
        return self._docling_available

    def parse_text(self, text: str) -> ParsedDocument:
        """ Parse plain text content for section structure.

        Uses the text fallback parser to detect markdown headers and
        all-caps section headers (common in SEC filings).
        """
        return self._parse_text_fallback(text, Path("inline"))

    def parse(
        self,
        file_path: Path,
        pipeline: Optional["PreprocessorPipeline"] = None,
        context: Optional["PluginContext"] = None,
    ) -> ParsedDocument:
        """Parse document preserving hierarchy.

        Args:
            file_path: Path to document file.
            pipeline: A fully-constructed
                :class:`~kgspin_core.preprocessing.PreprocessorPipeline`
                whose chain is applied to the raw file bytes before
                docling sees them. The pipeline is the **only**
                supported preprocessing surface. Callers
                construct it via
                :func:`~kgspin_core.preprocessing.build_pipeline_from_genre`
                and pass it in.
            context: The :class:`PluginContext` the pipeline hands to
                each plugin. Required when ``pipeline`` is non-empty;
                build it via
                :func:`~kgspin_core.preprocessing.build_preprocessor_context`
                so both training-time and inference-time callers
                construct contexts identically.

        Returns:
            ParsedDocument with sections and paragraphs.
        """
        file_path = Path(file_path)

        # PreprocessorPipeline is the only preprocessing
        # surface. The legacy preprocessors-as-config-dicts parameter
        # and the in-tree base-class plus stub resolver are retired.
        parse_path = file_path
        tmp_path: Optional[Path] = None
        if pipeline is not None and pipeline.plugins:
            if context is None:
                raise TypeError(
                    "DocumentParser.parse(pipeline=...) requires context=... "
                    "(build via kgspin_core.preprocessing."
                    "build_preprocessor_context). The PluginContext shape is "
                    "the parity-invariant surface."
                )
            preprocessed_text = pipeline.run_on_path(file_path, context)
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=file_path.suffix,
                delete=False,
                encoding="utf-8",
            )
            tmp.write(preprocessed_text)
            tmp.close()
            tmp_path = Path(tmp.name)
            parse_path = tmp_path

        try:
            # Plain text files - use fallback parser directly
            # (docling doesn't support .txt files)
            if parse_path.suffix.lower() == '.txt':
                doc = self._parse_fallback(parse_path)
            elif self._check_docling():
                try:
                    doc = self._parse_with_docling(parse_path)
                except Exception as _swallowed:
                    from kgspin_core.surface.refusal import record_swallow
                    record_swallow('execution.document_parser.parse', _swallowed)
                    doc = self._parse_fallback(parse_path)
            else:
                doc = self._parse_fallback(parse_path)
        finally:
            # Clean up temp file if we created one, also when parsing raised
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return doc

    def _parse_with_docling(
        self, file_path: Path, table_to_sentences: bool = False,
        list_to_sentences: bool = False,
        signature_to_sentences: bool = False,
        layout_lexicon: Any = None,
    ) -> ParsedDocument:
        """Parse using docling for structure extraction.

        ``layout_lexicon`` is the B11 seam: a
        ``signature_blocks.LayoutLexicon`` built from the bundle. ``None``
        means the empty lexicon — the genre-specific title-cell and
        legal-suffix guards stay inert.
        """
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        doc = result.document

        # Get clean text
        text = doc.export_to_text()

        # v3: Table-to-Sentence with positional insertion.
        # Insert synthetic sentences at each table's position in the document
        # so the emergent pass fan-out window covers surrounding prose naturally.
        table_sentence_count = 0
        table_char_ranges: List[Tuple[int, int]] = []
        if table_to_sentences:
            table_groups = self._extract_table_sentences(doc)
            if table_groups:
                text, table_char_ranges = self._insert_table_sentences_positionally(
                    doc, text, table_groups
                )
                table_sentence_count = sum(
                    len(sents) for _, sents in table_groups
                )
                logger.info(
                    "[TABLE-TO-SENTENCE] Inserted %d synthetic sentences from "
                    "%d tables at document positions",
                    table_sentence_count,
                    len(table_groups),
                )

        #  List-to-Sentence with positional insertion.
        list_sentence_count = 0
        list_char_ranges: List[Tuple[int, int]] = []
        if list_to_sentences:
            list_groups = self._extract_list_sentences(doc)
            if list_groups:
                text, list_char_ranges = self._insert_table_sentences_positionally(
                    doc, text, list_groups
                )
                list_sentence_count = sum(
                    len(sents) for _, sents in list_groups
                )
                logger.info(
                    "[LIST-TO-SENTENCE] Inserted %d synthetic sentences from "
                    "%d list groups at document positions",
                    list_sentence_count,
                    len(list_groups),
                )

        # Signature-block-to-Sentence with positional insertion.
        # Layout normalization only —
        # the structural normalizer (signature_blocks.normalize_signature_blocks)
        # detects ``/s/ Name — Title`` blocks and inserts a neutral synthetic
        # clause per signatory so the relationship matcher can reach them. No
        # entity/rel IDs are assigned here (vp-eng condition #7).
        sig_sentence_count = 0
        sig_char_ranges: List[Tuple[int, int]] = []
        if signature_to_sentences:
            from .signature_blocks import (
                _EMPTY_LEXICON,
                normalize_signature_blocks,
            )
            text, sig_char_ranges = normalize_signature_blocks(
                text, layout_lexicon or _EMPTY_LEXICON,
            )
            sig_sentence_count = len(sig_char_ranges)
            if sig_sentence_count:
                logger.info(
                    "[SIGNATURE-TO-SENTENCE] Inserted %d synthetic sentences "
                    "from signature blocks at document positions",
                    sig_sentence_count,
                )

        # Extract sections from docling document
        sections = self._extract_sections_from_docling(doc, text)

        # Extract paragraphs and map to sections
        paragraphs = self._extract_paragraphs_from_docling(doc, sections, text)

        # Extract metadata
        metadata = self._extract_metadata_from_docling(doc, file_path)
        if table_to_sentences and 'table_sentences_count' not in metadata:
            metadata['table_sentences_count'] = table_sentence_count
        if table_char_ranges:
            metadata['table_char_ranges'] = table_char_ranges
        if list_to_sentences:
            metadata['list_sentences_count'] = list_sentence_count
        if list_char_ranges:
            metadata['list_char_ranges'] = list_char_ranges
        if signature_to_sentences:
            metadata['signature_sentences_count'] = sig_sentence_count
        if sig_char_ranges:
            metadata['signature_char_ranges'] = sig_char_ranges

        return ParsedDocument(
            text=text,
            sections=sections,
            paragraphs=paragraphs,
            metadata=metadata,
        )

    @staticmethod
    def _normalize_cell_text(text: str) -> str:
        """v3: Normalize cell text to prevent concatenation noise.

        Fixes issues like "Johnson PlazaNew Brunswick" and "OfficerMs" by:
        - Inserting space at camelCase boundaries (uppercase following lowercase)
        - Stripping control characters
        - Normalizing whitespace
        """
        import re as _re
        # Strip control characters
        text = _re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        # Insert space at camelCase boundaries: lowercase followed by uppercase
        # e.g. "PlazaNew" → "Plaza New", "OfficerMs" → "Officer Ms"
        text = _re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        # Normalize whitespace
        text = _re.sub(r"\s+", " ", text).strip()
        return text

    def _extract_table_sentences(self, doc) -> List[Tuple[int, List[str]]]:
        """v3: Convert structured table data into positional synthetic sentences.

        Uses Docling's native TableItem objects (via doc.iterate_items()) to generate
        NER-friendly sentences from table rows. Each row becomes a sentence like:
        "[Col A] is [cell_a], [Col B] is [cell_b]."

        Returns a list of (item_index, sentences) tuples so the caller can insert
        sentences at the table's position in the document flow.

        No synthetic context prefix — the surrounding prose provides natural context
        via the emergent pass's fan-out window.

        No row content filtering — the pipeline is self-selecting.

        Filters out layout tables (<2 data columns AND <2 data rows).
        """
        from docling.datamodel.document import TableItem

        result: List[Tuple[int, List[str]]] = []
        raw_items = list(doc.iterate_items()) if hasattr(doc, 'iterate_items') else []
        # iterate_items() returns (item, level) tuples — unpack them
        items = [it[0] if isinstance(it, tuple) else it for it in raw_items]

        for idx, item in enumerate(items):
            if not isinstance(item, TableItem):
                continue

            # Get table data
            data = getattr(item, 'data', None)
            if data is None:
                continue

            table_cells = getattr(data, 'table_cells', [])
            num_rows = getattr(data, 'num_rows', 0)
            num_cols = getattr(data, 'num_cols', 0)

            # Filter layout tables: skip if <2 data columns AND <2 data rows
            if num_cols < 2 and num_rows < 2:
                continue

            # Extract column headers
            headers = {}  # col_idx -> header text
            for cell in table_cells:
                if getattr(cell, 'column_header', False):
                    col_idx = getattr(cell, 'start_col_offset_idx', 0)
                    cell_text = self._normalize_cell_text(getattr(cell, 'text', ''))
                    if cell_text:
                        headers[col_idx] = cell_text

            # Group cells by row (exclude header rows)
            rows: Dict[int, Dict[int, str]] = {}
            for cell in table_cells:
                if getattr(cell, 'column_header', False):
                    continue
                row_idx = getattr(cell, 'start_row_offset_idx', 0)
                col_idx = getattr(cell, 'start_col_offset_idx', 0)
                cell_text = self._normalize_cell_text(getattr(cell, 'text', ''))
                if cell_text:
                    if row_idx not in rows:
                        rows[row_idx] = {}
                    rows[row_idx][col_idx] = cell_text

            # Generate synthetic sentences for each data row
            table_sentences = []
            for row_idx in sorted(rows.keys()):
                row_data = rows[row_idx]
                if not row_data:
                    continue

                # Build column-value pairs
                pairs = []
                for col_idx in sorted(row_data.keys()):
                    col_name = headers.get(col_idx, f"Column {col_idx + 1}")
                    value = row_data[col_idx]
                    pairs.append(f"{col_name} is {value}")

                if pairs:
                    sentence = f"{', '.join(pairs)}."
                    table_sentences.append(sentence)

            if table_sentences:
                result.append((idx, table_sentences))

        return result

    def _extract_list_sentences(self, doc) -> List[Tuple[int, List[str]]]:
        """ Convert bulleted list items into extractable sentences.

        Follows the _extract_table_sentences() pattern. For each group of
        consecutive ListItem instances:
        - Detect "leader" pattern: text before a colon (≤100 chars).
          If found, repeat the leader as prefix for each bullet item.
        - Fallback: join bullet items with commas into a single sentence.

        Provenance: source_type="list_synthesis" in metadata. The
        source_sentence must reference the original bullet text.

        Returns list of (item_index, sentences) for positional insertion.
        """
        from docling.datamodel.document import ListItem

        raw_items = list(doc.iterate_items()) if hasattr(doc, 'iterate_items') else []
        items = [it[0] if isinstance(it, tuple) else it for it in raw_items]

        # Group consecutive list items
        groups: List[Tuple[int, List[str]]] = []
        current_group: List[str] = []
        group_start_idx = -1

        for idx, item in enumerate(items):
            if isinstance(item, ListItem):
                item_text = getattr(item, 'text', '').strip()
                if item_text:
                    if not current_group:
                        group_start_idx = idx
                    current_group.append(item_text)
            else:
                if current_group:
                    groups.append((group_start_idx, list(current_group)))
                    current_group = []
                    group_start_idx = -1

        # Flush last group
        if current_group:
            groups.append((group_start_idx, list(current_group)))

        # Convert groups to sentences
        result: List[Tuple[int, List[str]]] = []
        for start_idx, bullet_texts in groups:
            sentences = self._list_group_to_sentences(bullet_texts)
            if sentences:
                result.append((start_idx, sentences))

        return result

    @staticmethod
    def _list_group_to_sentences(bullet_texts: List[str]) -> List[str]:
        """Convert a group of bullet texts to extractable sentences.

         Two strategies:
        1. Leader pattern: if items have "leader: detail" format and leader ≤100
           chars, repeat leader as prefix for each item.
        2. Fallback: join with commas into a single sentence.
        """

        if not bullet_texts:
            return []

        # Detect leader pattern: text before first colon in each bullet
        leaders = []
        details = []
        for text in bullet_texts:
            colon_pos = text.find(':')
            if colon_pos > 0 and colon_pos <= 100:
                leader = text[:colon_pos].strip()
                detail = text[colon_pos + 1:].strip()
                if leader and detail:
                    leaders.append(leader)
                    details.append(detail)

        # Check if bullets share a common leader (or if each has its own)
        if len(leaders) == len(bullet_texts) and len(set(leaders)) == 1:
            # All items share the same leader — use it as prefix
            shared_leader = leaders[0]
            return [f"{shared_leader}: {d}." for d in details]

        if len(leaders) == len(bullet_texts):
            # Each item has its own leader:detail — keep as individual sentences
            return [f"{leader}: {d}." for leader, d in zip(leaders, details)]

        # Fallback: join with commas (semantically the same as replacing
        # bullets with commas)
        combined = ", ".join(bullet_texts)
        if not combined.endswith('.'):
            combined += "."
        return [combined]

    def _insert_table_sentences_positionally(
        self,
        doc,
        text: str,
        table_groups: List[Tuple[int, List[str]]],
    ) -> Tuple[str, List[Tuple[int, int]]]:
        """v3: Insert table sentences at their source position in text.

        For each table, finds the text of the item immediately before the table
        in the document flow and inserts synthetic sentences after that position
        in the exported text. This ensures table-derived entities get the correct
        sentence_index in the emergent pass, so the fan-out window covers
        surrounding prose (preambles, footnotes, section headers) naturally.

        Args:
            doc: Docling document object.
            text: The exported text from doc.export_to_text().
            table_groups: List of (item_index, sentences) from _extract_table_sentences().

        Returns:
            Tuple of (enriched_text, table_char_ranges) where table_char_ranges
            is a list of (start, end) char offsets for inserted table blocks.
            Used for lineage_type tagging downstream.
        """
        from docling.datamodel.document import TableItem

        raw_items = list(doc.iterate_items()) if hasattr(doc, 'iterate_items') else []
        items = [it[0] if isinstance(it, tuple) else it for it in raw_items]

        # Build insertion points: find the text of the preceding non-table item
        # and locate it in the exported text to determine where to insert.
        # Process in reverse order so earlier insertions don't shift later offsets.
        insertions: List[Tuple[int, str]] = []  # (char_offset, sentences_block)

        for item_idx, sentences in table_groups:
            sentences_block = "\n".join(sentences)

            # Find preceding text item to anchor the insertion point
            insert_offset = -1
            for back_idx in range(item_idx - 1, -1, -1):
                back_item = items[back_idx]
                if isinstance(back_item, TableItem):
                    continue
                back_text = getattr(back_item, 'text', '')
                if back_text and len(back_text.strip()) > 3:
                    # Find this text in the exported document text
                    pos = text.find(back_text.strip())
                    if pos >= 0:
                        insert_offset = pos + len(back_text.strip())
                        break

            if insert_offset < 0:
                # Fallback: look for the next text item after the table
                for fwd_idx in range(item_idx + 1, len(items)):
                    fwd_item = items[fwd_idx]
                    if isinstance(fwd_item, TableItem):
                        continue
                    fwd_text = getattr(fwd_item, 'text', '')
                    if fwd_text and len(fwd_text.strip()) > 3:
                        pos = text.find(fwd_text.strip())
                        if pos >= 0:
                            insert_offset = pos
                            break

            if insert_offset < 0:
                # Last resort: append to end
                insert_offset = len(text)

            insertions.append((insert_offset, sentences_block))

        # Sort by offset descending so we insert from end to start
        # (preserves earlier offsets)
        insertions.sort(key=lambda x: x[0], reverse=True)

        table_char_ranges: List[Tuple[int, int]] = []
        for offset, block in insertions:
            insert_text = "\n\n" + block + "\n\n"
            text = text[:offset] + insert_text + text[offset:]
            # Record the char range of the inserted block (after "\n\n" prefix)
            range_start = offset + 2  # skip leading "\n\n"
            range_end = range_start + len(block)
            table_char_ranges.append((range_start, range_end))

        # Ranges were built in reverse order — sort ascending for downstream use
        table_char_ranges.sort()

        return text, table_char_ranges

    def _extract_sections_from_docling(self, doc, text: str) -> List[DocumentSection]:
        """Extract section hierarchy from docling document."""
        sections = []
        section_stack: List[DocumentSection] = []  # Track parent sections
        char_offset = 0

        # Get all text elements with their types
        # Docling provides doc.texts which is an iterable of text elements
        try:
            # Try to iterate over document elements
            items = list(doc.iterate_items()) if hasattr(doc, 'iterate_items') else []
        except Exception as _swallowed:
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('execution.document_parser._extract_sections_from_docling', _swallowed)
            items = []

        section_counter = [0]  # Use list to mutate in nested function

        def make_section_id() -> str:
            section_counter[0] += 1
            return f"sec-{section_counter[0]}"

        for item in items:
            # Check if this is a heading
            item_type = getattr(item, 'label', None) or getattr(item, 'type', None)
            item_text = getattr(item, 'text', None) or str(item)

            if item_type and 'heading' in str(item_type).lower():
                # Determine heading level from type
                level = 1
                type_str = str(item_type).lower()
                for i in range(6, 0, -1):
                    if str(i) in type_str or f'h{i}' in type_str:
                        level = i
                        break

                # Find the heading text in the full document text
                heading_text = item_text.strip() if item_text else ""
                if heading_text:
                    start_pos = text.find(heading_text, char_offset)
                    if start_pos == -1:
                        start_pos = char_offset
                    end_pos = start_pos + len(heading_text)
                    char_offset = end_pos

                    # Find parent based on level
                    parent_id = None
                    while section_stack and section_stack[-1].level >= level:
                        section_stack.pop()
                    if section_stack:
                        parent_id = section_stack[-1].id

                    section = DocumentSection(
                        id=make_section_id(),
                        title=heading_text,
                        level=level,
                        start_char=start_pos,
                        end_char=end_pos,  # Will be updated when next section starts
                        parent_id=parent_id,
                        text="",  # Will be filled in second pass
                    )
                    sections.append(section)
                    section_stack.append(section)

        # Update section end positions and extract text
        for i, section in enumerate(sections):
            # Section ends where next same-or-higher level section starts, or at document end
            next_end = len(text)
            for j in range(i + 1, len(sections)):
                if sections[j].level <= section.level:
                    next_end = sections[j].start_char
                    break
            section.end_char = next_end
            section.text = text[section.start_char:section.end_char].strip()

        # If no sections found, create a default section
        if not sections:
            sections.append(DocumentSection(
                id="sec-1",
                title="Document",
                level=1,
                start_char=0,
                end_char=len(text),
                parent_id=None,
                text=text,
            ))

        return sections

    def _extract_paragraphs_from_docling(
        self,
        doc,  # noqa: ARG002  # protocol-conformance
        sections: List[DocumentSection],
        text: str,
    ) -> List[DocumentParagraph]:
        """Map paragraphs to their parent sections."""
        paragraphs = []
        para_counter = 0

        # Split text into paragraphs by double newlines
        para_pattern = re.compile(r'\n\s*\n')
        para_matches = list(para_pattern.finditer(text))

        # Build paragraph boundaries
        para_starts = [0]
        for match in para_matches:
            para_starts.append(match.end())

        para_ends = [m.start() for m in para_matches]
        para_ends.append(len(text))

        for start, end in zip(para_starts, para_ends):
            para_text = text[start:end].strip()
            if not para_text:
                continue

            para_counter += 1

            # Find the section this paragraph belongs to
            section_id = "sec-1"  # Default
            for section in sections:
                if section.start_char <= start < section.end_char:
                    section_id = section.id
                    break

            paragraphs.append(DocumentParagraph(
                id=f"para-{para_counter}",
                section_id=section_id,
                start_char=start,
                end_char=end,
                text=para_text,
            ))

        return paragraphs

    def _extract_metadata_from_docling(
        self,
        doc,
        file_path: Path,
    ) -> Dict[str, Any]:
        """Extract document metadata."""
        metadata: Dict[str, Any] = {
            "source_file": str(file_path),
            "file_type": file_path.suffix.lower(),
        }

        # Try to extract title from docling
        try:
            if hasattr(doc, 'title') and doc.title:
                metadata["title"] = doc.title
            elif hasattr(doc, 'name') and doc.name:
                metadata["title"] = doc.name
        except Exception as exc:
            logger.warning(
                "document title extraction failed (%s: %s); continuing "
                "without title metadata",
                type(exc).__name__, exc,
            )

        # Try to get page count for PDFs
        try:
            if hasattr(doc, 'pages'):
                metadata["page_count"] = len(list(doc.pages))
        except Exception as exc:
            logger.warning(
                "page count extraction failed (%s: %s); continuing "
                "without page_count metadata",
                type(exc).__name__, exc,
            )

        return metadata

    def _parse_fallback(self, file_path: Path) -> ParsedDocument:
        """Fallback parsing when docling is not available."""
        # Read the file
        content = file_path.read_text(encoding="utf-8", errors="ignore")

        # Detect if HTML
        is_html = (
            file_path.suffix.lower() in [".html", ".htm"]
            or content.strip().startswith("<")
        )

        if is_html:
            return self._parse_html_fallback(content, file_path)
        else:
            return self._parse_text_fallback(content, file_path)

    def _parse_html_fallback(self, content: str, file_path: Path) -> ParsedDocument:
        """Parse HTML without docling."""
        sections = []
        section_counter = 0

        # Extract headings and their positions
        heading_pattern = re.compile(
            r'<h([1-6])[^>]*>(.*?)</h\1>',
            re.IGNORECASE | re.DOTALL
        )

        # Strip HTML for clean text
        text = self._strip_html(content)

        # Find headings
        section_stack: List[DocumentSection] = []
        # headings are found in document order, so each one is searched for after the previous one (a repeated
        # title is not placed at its first occurrence)
        search_from = 0

        for match in heading_pattern.finditer(content):
            level = int(match.group(1))
            title = self._strip_html(match.group(2)).strip()

            if not title:
                continue

            section_counter += 1

            # Find this heading in clean text
            start_pos = text.find(title, search_from)
            if start_pos == -1:
                continue
            search_from = start_pos + len(title)

            # Find parent
            parent_id = None
            while section_stack and section_stack[-1].level >= level:
                section_stack.pop()
            if section_stack:
                parent_id = section_stack[-1].id

            section = DocumentSection(
                id=f"sec-{section_counter}",
                title=title,
                level=level,
                start_char=start_pos,
                end_char=len(text),  # Will be updated
                parent_id=parent_id,
                text="",
            )
            sections.append(section)
            section_stack.append(section)

        # Update end positions
        for i, section in enumerate(sections):
            next_end = len(text)
            for j in range(i + 1, len(sections)):
                if sections[j].level <= section.level:
                    next_end = sections[j].start_char
                    break
            section.end_char = next_end
            section.text = text[section.start_char:section.end_char].strip()

        # Default section if none found
        if not sections:
            sections.append(DocumentSection(
                id="sec-1",
                title="Document",
                level=1,
                start_char=0,
                end_char=len(text),
                parent_id=None,
                text=text,
            ))

        # Extract paragraphs
        paragraphs = self._extract_paragraphs_from_text(text, sections)

        return ParsedDocument(
            text=text,
            sections=sections,
            paragraphs=paragraphs,
            metadata={
                "source_file": str(file_path),
                "file_type": file_path.suffix.lower(),
            },
        )

    def _parse_text_fallback(self, content: str, file_path: Path) -> ParsedDocument:
        """Parse plain text."""
        text = content
        sections = []
        section_counter = 0

        # Look for markdown-style headers or all-caps lines as section indicators
        lines = text.split('\n')
        char_offset = 0
        section_stack: List[DocumentSection] = []

        for i, line in enumerate(lines):
            stripped = line.strip()

            # Markdown headers
            if stripped.startswith('#'):
                level = len(stripped) - len(stripped.lstrip('#'))
                if 1 <= level <= 6:
                    title = stripped.lstrip('#').strip()
                    if title:
                        section_counter += 1

                        # Find parent
                        parent_id = None
                        while section_stack and section_stack[-1].level >= level:
                            section_stack.pop()
                        if section_stack:
                            parent_id = section_stack[-1].id

                        section = DocumentSection(
                            id=f"sec-{section_counter}",
                            title=title,
                            level=level,
                            start_char=char_offset,
                            end_char=len(text),
                            parent_id=parent_id,
                            text="",
                        )
                        sections.append(section)
                        section_stack.append(section)

            # All-caps lines might be headers (if > 3 words)
            elif (
                stripped.isupper()
                and len(stripped) > 10
                and len(stripped.split()) >= 2
            ):
                section_counter += 1
                level = 2  # Assume level 2 for all-caps

                parent_id = None
                while section_stack and section_stack[-1].level >= level:
                    section_stack.pop()
                if section_stack:
                    parent_id = section_stack[-1].id

                section = DocumentSection(
                    id=f"sec-{section_counter}",
                    title=stripped.title(),
                    level=level,
                    start_char=char_offset,
                    end_char=len(text),
                    parent_id=parent_id,
                    text="",
                )
                sections.append(section)
                section_stack.append(section)

            char_offset += len(line) + 1  # +1 for newline

        # Update end positions
        for i, section in enumerate(sections):
            next_end = len(text)
            for j in range(i + 1, len(sections)):
                if sections[j].level <= section.level:
                    next_end = sections[j].start_char
                    break
            section.end_char = next_end
            section.text = text[section.start_char:section.end_char].strip()

        # Default section if none found
        if not sections:
            sections.append(DocumentSection(
                id="sec-1",
                title="Document",
                level=1,
                start_char=0,
                end_char=len(text),
                parent_id=None,
                text=text,
            ))

        # Extract paragraphs
        paragraphs = self._extract_paragraphs_from_text(text, sections)

        return ParsedDocument(
            text=text,
            sections=sections,
            paragraphs=paragraphs,
            metadata={
                "source_file": str(file_path),
                "file_type": file_path.suffix.lower(),
            },
        )

    def _extract_paragraphs_from_text(
        self,
        text: str,
        sections: List[DocumentSection],
    ) -> List[DocumentParagraph]:
        """Extract paragraphs from text and map to sections."""
        paragraphs = []
        para_counter = 0

        # Split by double newlines
        parts = re.split(r'\n\s*\n', text)
        char_offset = 0

        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                char_offset += len(part) + 2  # +2 for the split delimiter
                continue

            para_counter += 1

            # Find in original text
            start_pos = text.find(part_stripped, char_offset)
            if start_pos == -1:
                start_pos = char_offset
            end_pos = start_pos + len(part_stripped)

            # Find section
            section_id = "sec-1"
            for section in sections:
                if section.start_char <= start_pos < section.end_char:
                    section_id = section.id
                    break

            paragraphs.append(DocumentParagraph(
                id=f"para-{para_counter}",
                section_id=section_id,
                start_char=start_pos,
                end_char=end_pos,
                text=part_stripped,
            ))

            char_offset = end_pos

        return paragraphs

    def _strip_html(self, content: str) -> str:
        """Strip HTML tags and decode entities."""
        import html

        # Remove script/style
        text = re.sub(
            r'<(script|style)[^>]*>.*?</\1>',
            '',
            content,
            flags=re.DOTALL | re.IGNORECASE
        )
        # Replace block tags with newlines
        text = re.sub(
            r'</?(div|p|br|tr|li|h[1-6])[^>]*>',
            '\n',
            text,
            flags=re.IGNORECASE
        )
        # Remove remaining tags
        text = re.sub(r'<[^>]+>', ' ', text)
        # Decode entities
        text = html.unescape(text)
        # Clean whitespace
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()
