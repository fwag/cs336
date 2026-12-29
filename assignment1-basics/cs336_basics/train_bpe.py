import os
from typing import BinaryIO
import regex as re
from multiprocessing import Pool
from collections import Counter
from itertools import pairwise
from functools import partial
import pickle

#DATASET="./data/TinyStoriesV2-GPT4-valid.txt"
#DATASET="./data/TinyStoriesV2-GPT4-train.txt"
DATASET="./data/owt_train.txt"
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOD_TOKEN="<|endoftext|>"


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


## Usage
def pretokenize_chunk(boundary: tuple[int,int], 
                      input_path: int,
                      special_tokens: list[str]):
    start,end = boundary
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        escaped_special_tokens="|".join([re.escape(sp) for sp in special_tokens])
        parts=re.split(escaped_special_tokens,chunk)

        freq_table={}
        for part in parts:
            for match in re.finditer(PAT,part):
                item=match.group()
                #item=tuple(bytes([b]) for b in item.encode('utf-8'))
                freq_table[item]=freq_table.get(item,0)+1    

        return freq_table

def train_bpe(input_path:str, 
              vocab_size:int,
              special_tokens:list[str]) -> tuple[dict[int,bytes],list[tuple[bytes,bytes]]]:
    with open(input_path, "rb") as f:
        num_processes = 40
        merges=[]
        vocab = {i: bytes([i]) for i in range(0,256)}
        for idx, token in enumerate(special_tokens, start=len(vocab)):
            vocab[idx] = token.encode("utf-8")


        boundaries = find_chunk_boundaries(f, num_processes, EOD_TOKEN.encode("utf8"))

        worker = partial(
            pretokenize_chunk, 
            input_path=input_path, 
            special_tokens=special_tokens
        )

        with Pool(16) as p:
            tasks = list(zip(boundaries[:-1], boundaries[1:]))
            tmp_freq_tables=p.imap_unordered(worker, tasks)

            # pretokens count merge
            pt_freq_table=Counter()
            for ft in tmp_freq_tables:
                pt_freq_table.update(ft)

            string_freq_table = {k: v for k, v in pt_freq_table.items() if v >= 2}
            
            pt_freq_table = {
                tuple(bytes([b]) for b in word.encode('utf-8')): count
                for word, count in string_freq_table.items()
            }
            
            pair_counts={}
            pair2pts={}
            for pt, count in pt_freq_table.items():
                for pair in pairwise(pt):
                    pair_counts[pair]=pair_counts.get(pair,0)+count
                    pair2pts.setdefault(pair, set()).add(pt)
            
            next_id = len(vocab)
            while next_id < vocab_size:
                if not pair_counts:
                    break
                
                #lexmaxpair = max(pair_counts.items(), key=lambda item: (item[1], item[0]))
                #maxpair=lexmaxpair[0]
                maxpair = max(pair_counts, key=lambda p: (pair_counts[p], p))


                affected_pts = pair2pts.pop(maxpair, set())
                for pt in affected_pts:
                    count=pt_freq_table.pop(pt)
                    ind=0
                    new_pt=[]

                    for pair in pairwise(pt):
                        if pair in pair_counts:
                            pair_counts[pair]-=count                              
                            if pair_counts[pair]<=0:
                                del pair_counts[pair]
                        if pair in pair2pts:
                            pair2pts[pair].discard(pt)


                    while ind < len(pt):
                        if ind < len(pt)-1 and (pt[ind], pt[ind+1]) == maxpair:
                            new_pt.append(pt[ind] + pt[ind+1])
                            ind+=2
                        else:
                            new_pt.append(pt[ind])
                            ind+=1

                    new_pt = tuple(new_pt)

                    for pair in pairwise(new_pt):
                        pair_counts[pair]=pair_counts.get(pair,0)+count
                        pair2pts.setdefault(pair, set()).add(new_pt)

                    pt_freq_table[new_pt]=pt_freq_table.get(new_pt,0)+count

                vocab[next_id]=maxpair[0]+maxpair[1]
                next_id+=1
                merges.append(maxpair)

    return (vocab,merges)


if __name__ == '__main__':
    special_tokens=[EOD_TOKEN]
    vocab,merges=train_bpe(DATASET,32000,special_tokens)
    print(merges[:10])
    print(list(vocab.values())[256:260])

    with open("vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open("merges.pkl", "wb") as f:
        pickle.dump(merges, f)

