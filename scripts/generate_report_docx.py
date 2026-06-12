from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "docs" / "report_final.md"
DEFAULT_OUTPUT = ROOT / "docs" / "report_final.docx"
DEFAULT_REFERENCE = Path(
    r"C:\Users\tlx\OneDrive\Desktop\wenjian\蜜罐生成\设计文档-基于分布式协同与智能体诱捕的高校网络蜜罐系统.docx"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate report_final.docx with pandoc and WPS-oriented postprocessing.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference-doc", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--skip-image-replace", action="store_true")
    return parser.parse_args()


def preprocess_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r':::\s*\{custom-style="caption"\}\s*\n(.*?)\n:::', lambda m: f"{m.group(1).strip()}\n", text, flags=re.DOTALL)
    return text


def run_pandoc(source_md: Path, output_docx: Path, reference_doc: Path) -> None:
    command = [
        "pandoc",
        source_md.name,
        "--from=markdown+raw_attribute+pipe_tables",
        "--to=docx",
        f"--reference-doc={reference_doc}",
        f"--resource-path=.;{ROOT};{ROOT / 'docs'};{ROOT / 'outputs_blackwell_robust_15000_v4'}",
        "-o",
        str(output_docx),
    ]
    subprocess.run(command, cwd=source_md.parent, check=True)


def clear_header_footer(docx_path: Path) -> None:
    doc = Document(str(docx_path))
    for section in doc.sections:
        for container in (section.header, section.footer):
            for paragraph in container.paragraphs:
                paragraph.text = ""
    doc.save(str(docx_path))


def generate_docx(source: Path, output: Path, reference_doc: Path, skip_image_replace: bool = False) -> None:
    source = source.resolve()
    output = output.resolve()
    reference_doc = reference_doc.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source markdown not found: {source}")
    if not reference_doc.exists():
        raise FileNotFoundError(f"Reference docx not found: {reference_doc}")

    text = preprocess_markdown(source.read_text(encoding="utf-8"))

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        temp_md = temp_path / source.name
        temp_docx = temp_path / output.name
        temp_md.write_text(text, encoding="utf-8")
        assets_src = source.parent / "assets"
        assets_dst = temp_path / "assets"
        if assets_src.exists() and not assets_dst.exists():
            shutil.copytree(assets_src, assets_dst)
        outputs_src = ROOT / "outputs_blackwell_robust_15000_v4"
        outputs_dst = temp_path / "outputs_blackwell_robust_15000_v4"
        if outputs_src.exists() and not outputs_dst.exists():
            shutil.copytree(outputs_src, outputs_dst)

        run_pandoc(temp_md, temp_docx, reference_doc)
        clear_header_footer(temp_docx)

        subprocess.run(
            ["python", str(ROOT / "scripts" / "postprocess_docx_for_wps.py"), str(temp_docx)],
            check=True,
            cwd=ROOT,
        )

        if not skip_image_replace:
            subprocess.run(
                [
                    "python",
                    str(ROOT / "scripts" / "docx_replace_images_from_md.py"),
                    "--md",
                    str(source),
                    "--docx",
                    str(temp_docx),
                ],
                check=True,
                cwd=ROOT,
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(temp_docx, output)


def main() -> None:
    args = parse_args()
    generate_docx(args.source, args.output, args.reference_doc, args.skip_image_replace)
    print(f"Generated: {args.output}")


if __name__ == "__main__":
    main()
