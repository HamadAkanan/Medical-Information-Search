import gzip
import json
import os
from inverted_index import PositionalIndex


def measure_index_compression(
    pos_index: PositionalIndex,
    json_path: str = "index/positional_index.json",
    gz_path: str = "index/positional_index.json.gz",
) -> dict:
    """
    Serialize the positional index to JSON, compress it losslessly with gzip,
    decompress and verify exact equality against the original dictionary, and
    compute size metrics: S, C, ratio S/C, and space saving (1 - C/S) * 100%.
    """
    original_size = pos_index.save_json(json_path)
    compressed_size = pos_index.save_gzip(gz_path)

    with gzip.open(gz_path, "rb") as fp:
        restored = json.loads(fp.read().decode("utf-8"))

    verified_equal = (restored == pos_index.index)
    ratio = round(original_size / compressed_size, 2) if compressed_size > 0 else 0.0
    space_saving_pct = round((1.0 - (compressed_size / original_size)) * 100.0, 2) if original_size > 0 else 0.0

    # Also illustrate why tiny files can grow under gzip (header/Huffman overhead)
    tiny_sample = json.dumps({"diabetes": {"D1": [0]}}, separators=(",", ":")).encode("utf-8")
    tiny_gzip = gzip.compress(tiny_sample)

    return {
        "json_path": json_path,
        "gz_path": gz_path,
        "vocabulary_size": len(pos_index.index),
        "documents_count": len(pos_index.doc_ids),
        "original_bytes": original_size,
        "compressed_bytes": compressed_size,
        "original_kb": round(original_size / 1024.0, 2),
        "compressed_kb": round(compressed_size / 1024.0, 2),
        "compression_ratio": ratio,
        "space_saving_pct": space_saving_pct,
        "verified_equal": verified_equal,
        "tiny_example_raw_bytes": len(tiny_sample),
        "tiny_example_gzip_bytes": len(tiny_gzip),
        "small_file_note": (
            f"Note: A very small file can grow after gzip compression because gzip adds a fixed "
            f"header/footer and Huffman table overhead (for example, {len(tiny_sample)} bytes of JSON "
            f"becomes {len(tiny_gzip)} bytes gzipped). On our full positional index, repeated doc IDs, "
            f"brackets, and position digits compress efficiently (~{ratio}:1)."
        ),
    }


def ensure_compressed_files(
    pos_index: PositionalIndex,
    json_path: str = "index/positional_index.json",
    gz_path: str = "index/positional_index.json.gz",
) -> dict:
    """Create compressed files if missing, otherwise verify existing files directly."""
    if not (os.path.exists(json_path) and os.path.exists(gz_path)):
        return measure_index_compression(pos_index, json_path=json_path, gz_path=gz_path)

    original_size = os.path.getsize(json_path)
    compressed_size = os.path.getsize(gz_path)
    with gzip.open(gz_path, "rb") as fp:
        restored = json.loads(fp.read().decode("utf-8"))

    verified_equal = (restored == pos_index.index)
    ratio = round(original_size / compressed_size, 2) if compressed_size > 0 else 0.0
    space_saving_pct = round((1.0 - (compressed_size / original_size)) * 100.0, 2) if original_size > 0 else 0.0

    tiny_sample = json.dumps({"diabetes": {"D1": [0]}}, separators=(",", ":")).encode("utf-8")
    tiny_gzip = gzip.compress(tiny_sample)

    return {
        "json_path": json_path,
        "gz_path": gz_path,
        "vocabulary_size": len(pos_index.index),
        "documents_count": len(pos_index.doc_ids),
        "original_bytes": original_size,
        "compressed_bytes": compressed_size,
        "original_kb": round(original_size / 1024.0, 2),
        "compressed_kb": round(compressed_size / 1024.0, 2),
        "compression_ratio": ratio,
        "space_saving_pct": space_saving_pct,
        "verified_equal": verified_equal,
        "tiny_example_raw_bytes": len(tiny_sample),
        "tiny_example_gzip_bytes": len(tiny_gzip),
        "small_file_note": (
            f"Note: A very small file can grow after gzip compression because gzip adds a fixed "
            f"header/footer and Huffman table overhead (for example, {len(tiny_sample)} bytes of JSON "
            f"becomes {len(tiny_gzip)} bytes gzipped). On our full positional index, repeated doc IDs, "
            f"brackets, and position digits compress efficiently (~{ratio}:1)."
        ),
    }
