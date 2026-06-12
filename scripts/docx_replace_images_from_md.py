#!/usr/bin/env python3
"""Replace DOCX embedded images with original Markdown image assets."""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
NS = {"w": W_NS, "a": A_NS, "r": R_NS, "wp": WP_NS}
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


@dataclass(frozen=True)
class MarkdownImage:
    index: int
    source_ref: str
    resolved_path: Path


@dataclass(frozen=True)
class DocxImage:
    index: int
    rel_id: str
    media_path: str
    embedded_size: tuple[int, int] | None
    extent_emu: tuple[int, int] | None


@dataclass(frozen=True)
class Replacement:
    index: int
    source_ref: str
    source_path: Path
    media_path: str
    source_size: tuple[int, int] | None
    embedded_size: tuple[int, int] | None
    extent_emu: tuple[int, int] | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replace DOCX embedded images with Markdown source images.")
    parser.add_argument("--md", required=True, help="Path to the Markdown file.")
    parser.add_argument("--docx", required=True, help="Path to the target DOCX file.")
    parser.add_argument("--output", help="Write the updated DOCX to a new file.")
    parser.add_argument("--backup", help="Optional backup path. For in-place updates, a backup is always created.")
    parser.add_argument("--strict-ratio-threshold", type=float, default=0.02)
    return parser.parse_args()


def read_markdown_images(md_path: Path) -> list[MarkdownImage]:
    text = md_path.read_text(encoding="utf-8")
    images: list[MarkdownImage] = []
    for idx, match in enumerate(IMAGE_RE.finditer(text), start=1):
        source_ref = match.group(1).strip()
        resolved_path = (md_path.parent / source_ref).resolve()
        if not resolved_path.exists():
            alt_resolved = (Path.cwd() / source_ref).resolve()
            if alt_resolved.exists():
                resolved_path = alt_resolved
        if not resolved_path.exists():
            raise FileNotFoundError(f"Markdown image #{idx} not found: {source_ref} -> {resolved_path}")
        images.append(MarkdownImage(index=idx, source_ref=source_ref, resolved_path=resolved_path))
    return images


def read_docx_images(docx_path: Path) -> list[DocxImage]:
    with zipfile.ZipFile(docx_path) as zf:
        rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
        relmap = {
            rel.get("Id"): rel.get("Target")
            for rel in rels_root
            if (rel.get("Type") or "").endswith("/image")
        }
        doc_root = ET.fromstring(zf.read("word/document.xml"))
        images: list[DocxImage] = []
        index = 0
        for paragraph in doc_root.findall(".//w:body/w:p", NS):
            for drawing in paragraph.findall(".//w:drawing", NS):
                blip = drawing.find(".//a:blip", NS)
                if blip is None:
                    continue
                rel_id = blip.get(f"{{{R_NS}}}embed")
                if not rel_id:
                    continue
                target = relmap.get(rel_id)
                if not target:
                    raise ValueError(f"Missing image relationship target for {rel_id}")
                media_path = f"word/{target}"
                extent = drawing.find(".//wp:extent", NS)
                extent_emu = None
                if extent is not None and extent.get("cx") and extent.get("cy"):
                    extent_emu = (int(extent.get("cx")), int(extent.get("cy")))
                embedded_size = image_size_bytes(zf.read(media_path))
                index += 1
                images.append(
                    DocxImage(
                        index=index,
                        rel_id=rel_id,
                        media_path=media_path,
                        embedded_size=embedded_size,
                        extent_emu=extent_emu,
                    )
                )
        return images


def image_size(path: Path) -> tuple[int, int] | None:
    return image_size_bytes(path.read_bytes())


def image_size_bytes(data: bytes) -> tuple[int, int] | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data.startswith(b"\xff\xd8"):
        i = 2
        n = len(data)
        while i < n:
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9):
                continue
            if i + 1 >= n:
                break
            seglen = struct.unpack(">H", data[i : i + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                height, width = struct.unpack(">HH", data[i + 3 : i + 7])
                return (width, height)
            i += seglen
    return None


def extension_family(path: Path | str) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    if ext in {"jpg", "jpeg"}:
        return "jpeg"
    return ext


def relative_ratio_delta(image_size_px: tuple[int, int], extent_emu: tuple[int, int] | None) -> float:
    if extent_emu is None:
        return 0.0
    source_ratio = image_size_px[0] / image_size_px[1]
    target_ratio = extent_emu[0] / extent_emu[1]
    return abs(source_ratio - target_ratio) / source_ratio


def build_replacements(
    md_images: list[MarkdownImage],
    docx_images: list[DocxImage],
    ratio_threshold: float,
) -> list[Replacement]:
    if len(md_images) != len(docx_images):
        raise ValueError(f"Image count mismatch: Markdown has {len(md_images)} images, DOCX has {len(docx_images)} images.")
    replacements: list[Replacement] = []
    for md_image, docx_image in zip(md_images, docx_images):
        src_family = extension_family(md_image.resolved_path)
        dst_family = extension_family(docx_image.media_path)
        if src_family != dst_family:
            raise ValueError(
                f"Format mismatch for image #{md_image.index}: {md_image.resolved_path.name} ({src_family}) vs {docx_image.media_path} ({dst_family})"
            )
        source_size = image_size(md_image.resolved_path)
        if source_size is None:
            raise ValueError(f"Unsupported or unreadable image: {md_image.resolved_path}")
        ratio_delta = relative_ratio_delta(source_size, docx_image.extent_emu)
        if ratio_delta > ratio_threshold:
            raise ValueError(
                f"Aspect-ratio mismatch for image #{md_image.index}: {md_image.source_ref} vs {docx_image.media_path} "
                f"(delta={ratio_delta:.4f}, threshold={ratio_threshold:.4f})"
            )
        replacements.append(
            Replacement(
                index=md_image.index,
                source_ref=md_image.source_ref,
                source_path=md_image.resolved_path,
                media_path=docx_image.media_path,
                source_size=source_size,
                embedded_size=docx_image.embedded_size,
                extent_emu=docx_image.extent_emu,
            )
        )
    return replacements


def default_backup_path(docx_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return docx_path.with_name(f"{docx_path.stem}.backup-{timestamp}{docx_path.suffix}")


def resolve_output_paths(args: argparse.Namespace, docx_path: Path) -> tuple[Path, Path | None]:
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        backup_path = Path(args.backup).expanduser().resolve() if args.backup else None
        return output_path, backup_path
    output_path = docx_path
    backup_path = Path(args.backup).expanduser().resolve() if args.backup else default_backup_path(docx_path)
    return output_path, backup_path


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_updated_docx(
    docx_path: Path,
    output_path: Path,
    backup_path: Path | None,
    replacements: list[Replacement],
) -> None:
    if backup_path is not None:
        ensure_parent(backup_path)
        shutil.copy2(docx_path, backup_path)
    with zipfile.ZipFile(docx_path) as source_zip:
        original_entries = {info.filename: source_zip.read(info.filename) for info in source_zip.infolist()}
        original_document_xml = original_entries.get("word/document.xml")
    for replacement in replacements:
        original_entries[replacement.media_path] = replacement.source_path.read_bytes()
    ensure_parent(output_path)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as target_zip:
        for name, data in original_entries.items():
            target_zip.writestr(name, data)
    with zipfile.ZipFile(output_path) as updated_zip:
        if updated_zip.testzip() is not None:
            raise ValueError(f"ZIP integrity check failed for {output_path}")
        if updated_zip.read("word/document.xml") != original_document_xml:
            raise ValueError("word/document.xml changed unexpectedly during image replacement")


def main() -> int:
    args = parse_args()
    md_path = Path(args.md).expanduser().resolve()
    docx_path = Path(args.docx).expanduser().resolve()
    if not md_path.exists():
        print(f"Markdown file not found: {md_path}", file=sys.stderr)
        return 1
    if not docx_path.exists():
        print(f"DOCX file not found: {docx_path}", file=sys.stderr)
        return 1
    output_path, backup_path = resolve_output_paths(args, docx_path)
    md_images = read_markdown_images(md_path)
    docx_images = read_docx_images(docx_path)
    replacements = build_replacements(md_images, docx_images, args.strict_ratio_threshold)
    write_updated_docx(docx_path, output_path, backup_path, replacements)
    print(f"Updated DOCX: {output_path}")
    print(f"Backup DOCX: {backup_path}")
    print(f"Replaced images: {len(replacements)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
