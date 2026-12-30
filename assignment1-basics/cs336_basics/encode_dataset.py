#!/usr/bin/env python3
import argparse
import os
import time
from multiprocessing import Pool
from typing import BinaryIO
import numpy as np

from cs336_basics.tokenizer import Tokenizer

EOD_TOKEN = b"<|endoftext|>"

PRESETS = {
    "tinystories_valid": {
        "input": "data/TinyStoriesV2-GPT4-valid.txt",
        "output": "data/tinystories_valid.bin",
        "vocab": "vocab/vocab_tiny.pkl",
        "merges": "vocab/merges_tiny.pkl",
    },
    "tinystories_train": {
        "input": "data/TinyStoriesV2-GPT4-train.txt",
        "output": "data/tinystories_train.bin",
        "vocab": "vocab/vocab_tiny.pkl",
        "merges": "vocab/merges_tiny.pkl",
    },
    "owt_valid": {
        "input": "data/owt_valid.txt",
        "output": "data/owt_valid.bin",
        "vocab": "vocab/vocab_owt.pkl",
        "merges": "vocab/merges_owt.pkl",
    },
    "owt_train": {
        "input": "data/owt_train.txt",
        "output": "data/owt_train.bin",
        "vocab": "vocab/vocab_owt.pkl",
        "merges": "vocab/merges_owt.pkl",
    },
}


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Find byte boundaries snapping to the start of split_special_token.
    """
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def _encode_chunk_worker(args: tuple[str, int, int, str, str]) -> np.ndarray:
    """
    Worker function to tokenize a single byte-range chunk.
    """
    file_path, start, end, vocab_path, merges_path = args
    tokenizer = Tokenizer.from_files(
        vocab_path, merges_path, special_tokens=[EOD_TOKEN.decode("utf-8")]
    )

    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)

    text = chunk_bytes.decode("utf-8", errors="replace")
    ids = tokenizer.encode(text)
    return np.array(ids, dtype=np.uint16)


def encode_dataset(
    input_path: str,
    output_path: str,
    vocab_path: str,
    merges_path: str,
    num_processes: int = 4,
    chunks_per_process: int = 4,
):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not os.path.exists(vocab_path) or not os.path.exists(merges_path):
        raise FileNotFoundError(f"Tokenizer files not found: {vocab_path}, {merges_path}")

    file_size = os.path.getsize(input_path)
    desired_chunks = max(num_processes, num_processes * chunks_per_process)

    print(f"\n=======================================================")
    print(f"Input : {input_path} ({file_size / (1024 * 1024):.1f} MB)")
    print(f"Output: {output_path}")
    print(f"Processes: {num_processes} | Desired Chunks: {desired_chunks}")
    print(f"=======================================================")

    t0 = time.time()
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, desired_chunks, EOD_TOKEN)

    actual_chunks = len(boundaries) - 1
    print(f"Identified {actual_chunks} document-aligned chunks.")

    chunk_args = [
        (input_path, start, end, vocab_path, merges_path)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    total_tokens = 0
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with open(output_path, "wb") as out_f, Pool(processes=num_processes) as pool:
        for idx, token_arr in enumerate(pool.imap(_encode_chunk_worker, chunk_args), 1):
            token_arr.tofile(out_f)
            total_tokens += len(token_arr)
            elapsed = time.time() - t0
            throughput = total_tokens / elapsed if elapsed > 0 else 0
            print(
                f"[{idx:3d}/{actual_chunks:3d}] Chk tokens: {len(token_arr):8,d} | "
                f"Total tokens: {total_tokens:10,d} | "
                f"Elapsed: {elapsed:6.1f}s | "
                f"Throughput: {throughput:8,.0f} tok/s"
            )

    total_time = time.time() - t0
    out_size = os.path.getsize(output_path)
    compression = file_size / total_tokens if total_tokens > 0 else 0
    print(f"\nDone in {total_time:.1f}s ({total_time / 60:.2f} min).")
    print(f"Final output size : {out_size / (1024 * 1024):.1f} MB ({out_size:,} bytes)")
    print(f"Total token count : {total_tokens:,}")
    print(f"Compression ratio : {compression:.3f} bytes/token")


def main():
    parser = argparse.ArgumentParser(
        description="Tokenize a text dataset into a uint16 binary array."
    )
    parser.add_argument(
        "--dataset",
        choices=list(PRESETS.keys()) + ["all"],
        default="tinystories_valid",
        help="Preset dataset to tokenize (default: tinystories_valid).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Custom input text file path (overrides preset).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output binary file path (overrides preset).",
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default=None,
        help="Custom vocabulary pickle path (overrides preset).",
    )
    parser.add_argument(
        "--merges",
        type=str,
        default=None,
        help="Custom merges pickle path (overrides preset).",
    )
    parser.add_argument(
        "-p",
        "--num-processes",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of worker processes (default: cpu count).",
    )
    parser.add_argument(
        "-c",
        "--chunks-per-process",
        type=int,
        default=4,
        help="Number of chunks per process for granular progress and memory control.",
    )

    args = parser.parse_args()

    # Custom paths
    if args.input:
        if not (args.output and args.vocab and args.merges):
            parser.error("If --input is set, you must also provide --output, --vocab, and --merges.")
        encode_dataset(
            input_path=args.input,
            output_path=args.output,
            vocab_path=args.vocab,
            merges_path=args.merges,
            num_processes=args.num_processes,
            chunks_per_process=args.chunks_per_process,
        )
        return

    # Presets
    targets = list(PRESETS.keys()) if args.dataset == "all" else [args.dataset]
    for target in targets:
        cfg = PRESETS[target]
        encode_dataset(
            input_path=cfg["input"],
            output_path=cfg["output"],
            vocab_path=cfg["vocab"],
            merges_path=cfg["merges"],
            num_processes=args.num_processes,
            chunks_per_process=args.chunks_per_process,
        )


if __name__ == "__main__":
    main()
