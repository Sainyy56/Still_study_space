"""Exact cosine search + BM25 lexical ranking + redundancy-aware reranking."""
import math
import re
from collections import Counter
from functools import lru_cache
import numpy as np

STOP = set("a an the is are was were be been being to of in on at by for from and or but as it its this that these those what which how why when where who can could does do did explain define please me about tell give show more question follow up".split())

def tokens(text):
    # Keep numbers and scientific terminology; normalize common English plurals.
    output=[]
    for word in re.findall(r"\b[\w]+\b",text.casefold()):
        if word in STOP or len(word)<2 and not word.isdigit(): continue
        if len(word)>4 and word.endswith("ies"): word=word[:-3]+"y"
        elif len(word)>4 and word.endswith("s") and not word.endswith(("ss","us","is")): word=word[:-1]
        output.append(word)
    return output

@lru_cache(maxsize=8)
def corpus_index(texts):
    counts=[Counter(tokens(t)) for t in texts]
    lengths=np.array([sum(c.values()) for c in counts],dtype=float)
    df=Counter(w for c in counts for w in c)
    return counts,lengths,df

def bm25(query,texts,k1=1.5,b=.75):
    counts,lengths,df=corpus_index(tuple(texts))
    n=len(counts); scores=np.zeros(n,dtype=float)
    if not n:return scores
    avg=max(1.,float(lengths.mean()))
    for term in set(tokens(query)):
        freq=df.get(term,0)
        if not freq: continue
        idf=math.log(1+(n-freq+.5)/(freq+.5))
        tf=np.array([c.get(term,0) for c in counts],dtype=float)
        scores += idf*tf*(k1+1)/(tf+k1*(1-b+b*lengths/avg))
    return scores

def rank(query,chunks,semantic,top_k=4,hybrid=True,minimum=.45):
    """Select diverse candidates; retain raw cosine for the independent refusal gate."""
    if not chunks:return []
    semantic=np.asarray(semantic,dtype=float)
    lex=bm25(query,[c["text"] for c in chunks]) if hybrid else np.zeros(len(chunks))
    # Bounded lexical boost: lexical matches cannot independently pass the semantic threshold.
    peak=float(lex.max())
    normalized=lex/peak if peak>0 else lex
    combined=semantic + .18*normalized
    # Scope filtering stays semantic. Enforce a generous candidate floor, not a combined-score gate.
    candidates=np.argsort(-combined,kind="stable").tolist()
    seen=[]; results=[]
    while candidates and len(results)<top_k:
        def value(i):
            terms=set(tokens(chunks[i]["text"]))
            redundancy=max((len(terms & old)/max(1,len(terms|old)) for old in seen),default=0.)
            return combined[i]-(.12*redundancy if hybrid else 0), redundancy, terms
        best=max(candidates,key=lambda i:value(i)[0]); candidates.remove(best)
        _,redundancy,terms=value(best)
        if redundancy>=.85:continue
        seen.append(terms)
        results.append((best,float(semantic[best]),float(lex[best]),float(combined[best])))
    return results
