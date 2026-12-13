"""Shrink + split a too-large image folder so it fits GitHub web upload.

Problem it solves (2026-12-10): the vegetable/fruit test photos for the
AI entry-inspection system were too large to upload to GitHub
(web upload: 25 MB per file; git push: hard block over 100 MB).

What it does, in two safe steps — it never touches the source folder:
  1. Copies every image under --src to --out/resized, shrinking the long
     edge to 1600 px (JPEG quality 80). This is safe for this project:
     ocr_model.py already downscales OCR input to MAX_IMAGE_SIDE = 1600
     before running EasyOCR, so OCR sees the same pixels; detection
     still gets a 1600 px image.
  2. Packs the resized images into numbered zips of at most --max-mb
     (default 20 MB, safely under GitHub's 25 MB web-upload limit),
     e.g. veg_fruit_part01.zip, veg_fruit_part02.zip, ...

Usage on the user's Windows machine (Python + Pillow are already
project dependencies — see requirements.txt):

    python tools/shrink_and_split.py --src "D:\\ai-entry-inspector\\蔬菜水果" --out "D:\\ai-entry-inspector\\蔬菜水果_上傳版"

    # Preview only, change nothing:
    python tools/shrink_and_split.py --src "D:\\ai-entry-inspector\\蔬菜水果" --out "D:\\ai-entry-inspector\\蔬菜水果_上傳版" --dry-run

Then upload each veg_fruit_partNN.zip to GitHub (web upload, one at a
time) or send them in this chat. The plant_products scores stay marked
"待補" until this pack arrives.
"""

import argparse
import os
import zipfile
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def iter_images(src: Path):
    return sorted(
        (p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: str(p.relative_to(src)),
    )


def shrink_one(src_path: Path, dst_path: Path, long_edge: int, quality: int) -> int:
    """Resize (only shrink) and save as JPEG. Returns output size in bytes."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, long_edge / max(w, h))
        if scale < 1.0:
            im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        im.save(dst_path, "JPEG", quality=quality, optimize=True)
    return dst_path.stat().st_size


def pack_zips(files, out_dir: Path, stem: str, max_bytes: int):
    """Pack files (in sorted order) into zips each <= max_bytes. Returns list of (name, bytes)."""
    parts = []
    part_no = 1
    current = None  # (zipfile, path, size)

    def new_part():
        nonlocal part_no, current
        name = f"{stem}_part{part_no:02d}.zip"
        path = out_dir / name
        current = (zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED), path, 0)
        part_no += 1
        return current

    new_part()
    for f in files:
        size = f.stat().st_size
        zf, path, total = current
        if total > 0 and total + size > max_bytes:
            zf.close()
            parts.append((path.name, total))
            new_part()
            zf, path, total = current
        zf.write(f, arcname=str(f.relative_to(out_dir)))
        current = (zf, path, total + size)
    if current:
        current[0].close()
        parts.append((current[1].name, current[2]))
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Folder with the original vegetable/fruit photos")
    ap.add_argument("--out", required=True, help="Output folder (resized/ + veg_fruit_partNN.zip go here)")
    ap.add_argument("--long-edge", type=int, default=1600)
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--max-mb", type=int, default=20, help="Max MB per zip (GitHub web upload limit is 25)")
    ap.add_argument("--stem", default="veg_fruit")
    ap.add_argument("--dry-run", action="store_true", help="Only report sizes, write nothing")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if not src.is_dir():
        raise SystemExit(f"找不到來源資料夾: {src}")
    images = iter_images(src)
    if not images:
        raise SystemExit(f"在 {src} 裡沒有找到圖片（搜尋副檔名：{sorted(IMAGE_EXTS)}）")

    orig_bytes = sum(p.stat().st_size for p in images)
    print(f"找到 {len(images)} 張圖片，原始共 {orig_bytes / 1024 / 1024:.1f} MB")
    if args.dry_run:
        print("Dry run：未寫入任何檔案。請確認張數與總大小後，去掉 --dry-run 再執行。")
        return

    resized_dir = out / "resized"
    resized = []
    for p in images:
        rel = p.relative_to(src).with_suffix(".jpg")
        dst = resized_dir / rel
        shrink_one(p, dst, args.long_edge, args.quality)
        resized.append(dst)
    resized_bytes = sum(p.stat().st_size for p in resized)
    print(f"縮圖後共 {resized_bytes / 1024 / 1024:.1f} MB（長邊 ≤ {args.long_edge}px，JPEG q{args.quality}）")

    parts = pack_zips(resized, out, args.stem, args.max_mb * 1024 * 1024)
    print(f"已打包成 {len(parts)} 個 zip（每包 ≤ {args.max_mb} MB）：")
    for name, size in parts:
        print(f"  {name}: {size / 1024 / 1024:.1f} MB")
    print(f"來源資料夾未更動。縮圖在 {resized_dir}，請逐一上傳 zip 到 GitHub。")


if __name__ == "__main__":
    main()
