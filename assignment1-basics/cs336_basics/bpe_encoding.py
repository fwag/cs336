import pickle
import regex as re
from itertools import pairwise

EXAMPLE="the cat ate banana aaa ☯"
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
VOCAB="./vocab/vocab_tiny.pkl"
MERGES="./vocab/merges_tiny.pkl"

if __name__ == "__main__":
    print("hello")

    with open(VOCAB, "rb") as vocab_f:
        with open(MERGES, "rb") as merges_f:
            vocab=pickle.load(vocab_f)
            vocab_inv = {v: k for k, v in vocab.items()}

            merges=pickle.load(merges_f)
            pretokens=re.findall(PAT,EXAMPLE)

            print(pretokens)
            merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

            encoded=[]
            for pt in pretokens:
                pt_b=[bytes([b]) for b in pt.encode("utf-8")]

                while len(pt_b)>1:
                    ranks={}

                    done = True
                    for pair in pairwise(pt_b):
                        rank=merge_ranks.get(pair)
                        if rank is not None:
                            ranks[rank]=pair
                            done = False

                    if done:
                        break

                    pair2replace_rank = min(ranks)
                    pair2replace = ranks[pair2replace_rank]
                    print(pair2replace_rank, " = ", pair2replace)

                    i=0
                    while i < len(pt_b)-1:
                        pair=(pt_b[i],pt_b[i+1])
                        print(i, ">>>", pair)
                        if pair == pair2replace:
                            pt_b[i:i+2]=[pair2replace[0]+pair2replace[1]]
                        i+=1
                    print(pt_b)

                print(pt_b)

                for tok in pt_b:
                    tokenid=vocab_inv.get(tok)
                    if tokenid is not None:
                        encoded.append(tokenid)

                print("-----------")

            print(encoded)

            ## test encoded
            decoded=[]
            for tokenid in encoded:
                decoded.append(vocab[tokenid])
            print(decoded)
            print(b"".join(decoded).decode("utf-8",errors="replace"))



