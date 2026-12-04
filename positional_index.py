from nltk.stem import PorterStemmer


def positional_index(mot, donnees):
    stemmer = PorterStemmer()
    terme = stemmer.stem(mot.lower())
   
    postings = {}
    nb_docs = 0

    for docno, pos in donnees.items():
        if terme in pos:
            nb_docs += 1
            postings[docno] = pos[terme]


    return {"mot":terme, "nb_docs": nb_docs, "docs": postings}





