from collections.abc import Iterable, Iterator
import pickle
import regex as re
from itertools import pairwise

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(self, 
                 vocab: dict[int, bytes], 
                 merges: list[tuple[bytes, bytes]],
                 special_tokens:list[str] | None=None): 
        """ 
        Construct a tokenizer from a given vocabulary, list of merges, and (optionally) a list of special tokens. 
        """
        self.vocab=vocab
        self.merges=merges
        self.vocab_inv = {v: k for k, v in vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)} 
        self.special_tokens=special_tokens
        self.pat=re.compile(PAT)

        
    @classmethod
    def from_files(cls, 
                   vocab_filepath: str, 
                   merges_filepath: str, 
                   special_tokens: list[str] | None = None):
        """
        Class method that constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the
        same format that your BPE training code output) and (optionally) a list of special tokens.
        """  
        with open(vocab_filepath, "rb") as vocab_f, open(merges_filepath, "rb") as merges_f:
                vocab=pickle.load(vocab_f)
                merges=pickle.load(merges_f)
                return cls(vocab,merges,special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        Encode an input text into a sequence of token IDs.
        """
        if self.special_tokens:
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            escaped_special_tokens="|".join([re.escape(sp) for sp in sorted_specials])
            pattern = f"({escaped_special_tokens})"
            parts=re.split(pattern,text)
        else:
            parts=[text]

        encoded=[]
        for part in parts:
            if not part:
                continue

            if self.special_tokens and part in self.special_tokens:
                tokenid=self.vocab_inv.get(part.encode("utf-8"))
                encoded.append(tokenid)
                continue

            pretokens=re.findall(self.pat,part)

            for pt in pretokens:
                pt_b=[bytes([b]) for b in pt.encode("utf-8")]

                while len(pt_b)>1:
                    ranks={}

                    done = True
                    for pair in pairwise(pt_b):
                        rank=self.merge_ranks.get(pair)
                        if rank is not None:
                            ranks[rank]=pair
                            done = False

                    if done:
                        break

                    pair2replace_rank = min(ranks)
                    pair2replace = ranks[pair2replace_rank]

                    i=0
                    while i < len(pt_b)-1:
                        pair=(pt_b[i],pt_b[i+1])
                        if pair == pair2replace:
                            pt_b[i:i+2]=[pair2replace[0]+pair2replace[1]]
                        i+=1


                for tok in pt_b:
                    tokenid=self.vocab_inv.get(tok)
                    if tokenid is not None:
                        encoded.append(tokenid)


        return encoded
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]: 
        """
        Given an iterable of strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
        required for memory-efficient tokenization of large files that we cannot directly load into memory.
        """
        for chunk in iterable:
            yield from self.encode(chunk)
    

    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs into text.
        """ 
        decoded=[]
        for tokenid in ids:
            decoded.append(self.vocab[tokenid])
        return b"".join(decoded).decode("utf-8",errors="replace")
