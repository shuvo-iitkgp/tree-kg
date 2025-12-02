# src/treekg/parse.py

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pdfplumber

from src.treekg.graph import (
    TreeKGGraph,
    KGNode,
    NodeLayer,
    VerticalEdgeType,
)


CHAPTER_RE = re.compile(
    r"^\s*(Chapter\s+(\d+)\b|(\d+)\s+([A-Z][\w \-,:()]+))"
)
SECTION_RE = re.compile(
    r"^\s*(\d+)\.(\d+)\s+([A-Z][\w \-,:()]+)"
)
SUBSECTION_RE = re.compile(
    r"^\s*(\d+)\.(\d+)\.(\d+)\s+([A-Z][\w \-,:()]+)"
)


@dataclass
class Heading:
    level: NodeLayer
    number: str
    title: str
    node_id: str


class PDFTextbookParser:
    def __init__(
        self,
        pdf_path: str,
        book_id: str,
        book_title: Optional[str] = None,
    ):
        self.pdf_path = pdf_path
        self.book_id = book_id
        self.book_title = book_title or book_id

    def extract_lines(self) -> List[str]:
        lines: List[str] = []
        with pdfplumber.open(self.pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                page_lines = text.splitlines()
                for ln in page_lines:
                    ln = ln.rstrip()
                    if ln:
                        lines.append(ln)
        return lines

    def parse_headings(self, lines: List[str]) -> Tuple[List[Heading], Dict[str, str]]:
        """
        Returns:
            headings: list of Heading objects in document order
            body_text: mapping from heading.node_id to raw text under that heading
        """
        headings: List[Heading] = []
        body_map: Dict[str, List[str]] = {}

        current_head: Optional[Heading] = None

        for ln in lines:
            m_sub = SUBSECTION_RE.match(ln)
            m_sec = SECTION_RE.match(ln)
            m_ch = CHAPTER_RE.match(ln)

            if m_sub:
                chap, sec, sub, title = m_sub.groups()
                number = f"{chap}.{sec}.{sub}"
                node_id = f"{self.book_id}::subsec::{number}"
                head = Heading(
                    level=NodeLayer.SUBSECTION,
                    number=number,
                    title=title.strip(),
                    node_id=node_id,
                )
                headings.append(head)
                current_head = head
                body_map.setdefault(node_id, [])
                continue

            if m_sec:
                chap, sec, title = m_sec.groups()
                number = f"{chap}.{sec}"
                node_id = f"{self.book_id}::sec::{number}"
                head = Heading(
                    level=NodeLayer.SECTION,
                    number=number,
                    title=title.strip(),
                    node_id=node_id,
                )
                headings.append(head)
                current_head = head
                body_map.setdefault(node_id, [])
                continue

            if m_ch:
                # supports both "Chapter k Title" and "k Title"
                if m_ch.group(2):  # "Chapter k"
                    chap_num = m_ch.group(2)
                    title_part = ln.split(m_ch.group(0), 1)[-1].strip()
                    title = title_part or "Chapter " + chap_num
                else:  # "k Title"
                    chap_num = m_ch.group(3)
                    title = m_ch.group(4).strip()
                number = chap_num
                node_id = f"{self.book_id}::chap::{number}"
                head = Heading(
                    level=NodeLayer.CHAPTER,
                    number=number,
                    title=title,
                    node_id=node_id,
                )
                headings.append(head)
                current_head = head
                body_map.setdefault(node_id, [])
                continue

            # non heading line goes to current heading body
            if current_head is not None:
                body_map[current_head.node_id].append(ln)

        body_text: Dict[str, str] = {
            k: "\n".join(v).strip() for k, v in body_map.items()
        }
        return headings, body_text


    def build_graph(self) -> TreeKGGraph:
        lines = self.extract_lines()
        headings, body_text = self.parse_headings(lines)

        kg = TreeKGGraph()

        # 0. Book node
        book_node = KGNode(
            node_id=self.book_id,
            layer=NodeLayer.BOOK,
            name=self.book_title,
            description="",
            attrs={"kind": "book"},
        )
        kg.add_node(book_node)

        # 1. Index SECTIONS and SUBSECTIONS only from parsed headings
        sections: Dict[str, Heading] = {}
        subsections: Dict[str, Heading] = {}

        for h in headings:
            if h.level == NodeLayer.SECTION:
                sections[h.number] = h
            elif h.level == NodeLayer.SUBSECTION:
                subsections[h.number] = h

        # 2. Derive chapter numbers from section / subsection numbers
        #    e.g. "3.2" -> chapter "3", "7.5.1" -> chapter "7"
        chap_nums = set()
        for num in sections.keys():
            chap_nums.add(num.split(".")[0])
        for num in subsections.keys():
            chap_nums.add(num.split(".")[0])

        # remove weird "0" chapters if they appear
        chap_nums = {c for c in chap_nums if c != "0"}

        # helper: sort numerically when possible
        def _chap_sort_key(s: str):
            m = re.match(r"^\d+", s)
            return int(m.group(0)) if m else 10**9

        chapters: Dict[str, Heading] = {}
        for chap_num in sorted(chap_nums, key=_chap_sort_key):
            node_id = f"{self.book_id}::chap::{chap_num}"
            # we no longer trust text chapter titles; keep it simple
            title = f"Chapter {chap_num}"
            chapters[chap_num] = Heading(
                level=NodeLayer.CHAPTER,
                number=chap_num,
                title=title,
                node_id=node_id,
            )

        # 3. Add CHAPTER nodes
        for num, h in chapters.items():
            desc = ""  # no reliable chapter-level body text; keep empty
            node = KGNode(
                node_id=h.node_id,
                layer=NodeLayer.CHAPTER,
                name=f"{h.title}",
                description=desc,
                attrs={"kind": "chapter", "chapter_number": num},
            )
            kg.add_node(node)
            kg.add_vertical_edge(
                parent_id=book_node.node_id,
                child_id=h.node_id,
                edge_type=VerticalEdgeType.HAS_SUBSECTION,
            )

        # 4. Add SECTION nodes, attached to their inferred chapters
        for num, h in sections.items():
            desc = body_text.get(h.node_id, "")
            chap_num = num.split(".")[0]
            parent_chap = chapters.get(chap_num)
            if parent_chap is None:
                # no corresponding chapter (should not happen now)
                continue

            node = KGNode(
                node_id=h.node_id,
                layer=NodeLayer.SECTION,
                name=f"Section {num}: {h.title}",
                description=desc,
                attrs={
                    "kind": "section",
                    "chapter_number": chap_num,
                    "section_number": num,
                },
            )
            kg.add_node(node)
            kg.add_vertical_edge(
                parent_id=parent_chap.node_id,
                child_id=h.node_id,
                edge_type=VerticalEdgeType.HAS_SUBSECTION,
            )

        # 5. Add SUBSECTION nodes, attached to sections
        for num, h in subsections.items():
            desc = body_text.get(h.node_id, "")
            parts = num.split(".")
            if len(parts) != 3:
                continue
            chap_num, sec_idx, _ = parts
            sec_num = f"{chap_num}.{sec_idx}"
            parent_sec = sections.get(sec_num)
            if parent_sec is None:
                continue

            node = KGNode(
                node_id=h.node_id,
                layer=NodeLayer.SUBSECTION,
                name=f"Subsection {num}: {h.title}",
                description=desc,
                attrs={
                    "kind": "subsection",
                    "chapter_number": chap_num,
                    "section_number": sec_num,
                    "subsection_number": num,
                },
            )
            kg.add_node(node)
            kg.add_vertical_edge(
                parent_id=parent_sec.node_id,
                child_id=h.node_id,
                edge_type=VerticalEdgeType.HAS_SUBSECTION,
            )

        return kg
