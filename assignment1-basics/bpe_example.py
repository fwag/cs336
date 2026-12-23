from itertools import pairwise

corpus = """low low low low low
lower lower widest widest widest
newest newest newest newest newest newest"""

MAX_UTF8=256

dictionary = {i: bytes([i]) for i in range(0,MAX_UTF8)}
dictionary[MAX_UTF8] = b"<|endoftext|>"
#print(dictionary)

splitted = corpus.replace('\n', ' ').split(' ')

#pretokenization
pretok_dict={}
for split in splitted:
    key=tuple(bytes([b]) for b in split.encode('utf-8'))
    pretok_dict[key]=pretok_dict.get(key,0)+1

print(pretok_dict)

#merge
i=0
while i < 6:
    freq_dict={}
    for pt, wcount in pretok_dict.items():
        for pair in pairwise(pt):
                freq_dict[pair]=freq_dict.get(pair,0)+wcount

    print(freq_dict)
    lexmaxpair = max(freq_dict.items(), key=lambda item: (item[1], item[0]))
    print(lexmaxpair[0])

    size=len(dictionary)
    dictionary[size]=b"".join(lexmaxpair[0])

    new_dict = {}
    for pt,wcount in pretok_dict.items():
        new_pt=[]

        ind=0
        while ind < len(pt):
            if ind < len(pt)-1 and (pt[ind], pt[ind+1]) == lexmaxpair[0]:
                new_pt.append(pt[ind] + pt[ind+1])
                ind+=2
            else:
                new_pt.append(pt[ind])
                ind+=1

        new_dict[tuple(new_pt)]=wcount

    pretok_dict=new_dict
    print(pretok_dict)
    print("-------------")
    i+=1

new_items = {k: v for k, v in dictionary.items() if k >= MAX_UTF8}
print(new_items)



