import re
import string
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer
from nltk.util import ngrams
from lexique import vocabulaire_corpus
from positional_index import positional_index
from chargements import charger_donnees, charger_stopWord
from tolerance import corriger_mot
 
OPERATEURS = {"and", "or", "not"}
 
 
def preparer_requete_tfidf(requete_texte, stop_words):
    stemmer = PorterStemmer()
    fdist = FreqDist()
    for mot in requete_texte.split():
        m_low = mot.lower().strip(string.punctuation)

        if not m_low or m_low in {"and", "or", "not"} or "\\" in m_low or "*" in m_low:

            continue
        m_stem = stemmer.stem(m_low)
        if stop_words and (m_low in stop_words or m_stem in stop_words):
            continue
        fdist[m_stem] += 1
    return fdist
 
 
def requete_txtCorrige(contenu, stop_words=None, vocab=None):
    contenu = contenu.replace('"', ' " ')
    stemmer = PorterStemmer()
    corrige_word = []
    corrections = {}
 
    for mot in contenu.split():
        nu = mot.strip(string.punctuation)
        
        nu_low = nu.lower()
 
        if (
            mot.lower() in OPERATEURS
            or any(c in mot for c in '"*\\')
            or len(nu_low) <= 2
            or not nu_low.isalpha()
        ):
            corrige_word.append(mot)
            continue
 
        if stop_words and nu_low in stop_words:
            corrige_word.append(mot)
            continue
 
        mot_stem = stemmer.stem(nu_low)
        if vocab and (nu_low in vocab or mot_stem in vocab):
            corrige_word.append(mot)
            continue
 
        corrige = corriger_mot(nu_low)
        if corrige != nu_low:
            corrections[nu] = corrige
            mot = mot.replace(nu, corrige)
 
        corrige_word.append(mot)
 
    return " ".join(corrige_word), corrections
 
def proximite_position(a, b, ecart, nom_doc, donnees=None):

    stemmer = PorterStemmer()
    if donnees is None:
        _,_,donnees = charger_donnees(nom_doc)
    mots = [stemmer.stem(a.lower()), stemmer.stem(b.lower())]

    motIndex = [positional_index(mot, donnees)["docs"] for mot in mots]

    com_docs= list(motIndex[0].keys())
    for postings in motIndex[1:]:
        com_docs = [doc for doc in com_docs if doc in postings]

    result = []
    for docno in com_docs:
        prem_pos = motIndex[0][docno]
        deu_pos = motIndex[1][docno]
        
        for pos_debut in prem_pos:
            tr = False
            for i in range(0, ecart + 1):
                if (pos_debut + i) in deu_pos:
                    tr = True
                    break
            if tr:
                result.append(docno)
                break

    return result
 
 
def phrase_position(phrase, nom_doc, donnees=None):
    if not phrase:
        return []
 
    if donnees is None:
        _,_,donnees = charger_donnees(nom_doc)
 
    stemmer = PorterStemmer()
    mots = [stemmer.stem(j.lower()) for j in phrase]
 
    motIndex = [positional_index(mot, donnees)["docs"] for mot in mots]
 
    com_docs = list(motIndex[0].keys())
    for postings in motIndex[1:]:
        com_docs = [doc for doc in com_docs if doc in postings]
 
    result = []
    for docno in com_docs:
        prem_pos = motIndex[0][docno]
        for pos_debut in prem_pos:
            tr = True
            for offset in range(1, len(mots)):
                suiv_pos = motIndex[offset][docno]
                if (pos_debut + offset) not in suiv_pos:
                    tr = False
                    break
            if tr:
                result.append(docno)
                break
 
    return result
 
 
def recherche_mots_simples(mots_liste, nom_doc, donnees=None, stop_words=None):
    if not mots_liste:
        return []
 
    if donnees is None:
        _,_,donnees = charger_donnees(nom_doc)
 
    stemmer = PorterStemmer()
    utils = []
    for mot in mots_liste:
        m_low = mot.lower().strip(string.punctuation)
        if not m_low:
            continue
        if stop_words and (m_low in stop_words or stemmer.stem(m_low) in stop_words):
            continue
        utils.append(m_low)
 
    if not utils:
        utils = [m.lower().strip(string.punctuation) for m in mots_liste if m.strip(string.punctuation)]
    if not utils:
        return []
 
    ens_docs = []
    for mot in utils:
        mot_stem = stemmer.stem(mot)
        docs_mot = set(positional_index(mot_stem, donnees)["docs"].keys())
        ens_docs.append(docs_mot)
 
    return list(set.union(*ens_docs))
 
 
def decouper_par_mot(mots, sep_pos):
    morceaux = []
    aux = 0
    fin = len(mots)
 
    if sep_pos:
        for i in sep_pos:
            if aux < i:
                morceaux.append(mots[aux:i])
            
            aux = i + 1
 
        if aux < fin:
            morceaux.append(mots[aux:fin])
    else:
        morceaux.append(mots)
 
    return morceaux
 
 
def eval_blocs(blocs_or):
    docs_union = set()
 
    for bloc in blocs_or:
        if not bloc:
            continue
 
        if isinstance(bloc[0], list):
            ens_and = [set(sous_liste) for sous_liste in bloc if sous_liste]
            if len(ens_and) == len(bloc):
                docs_bloc = set.intersection(*ens_and)
            else:
                docs_bloc = set()
        else:
            docs_bloc = set(bloc)
 
        docs_union |= docs_bloc
 
    return list(docs_union)
 
 
def eval_morceau(morceau, m_guil, positions, nom_doc, donnees, stop_words):
    if not morceau:
        return []
 
    neg = morceau[0].lower() == "not"
    
    cible = morceau[1:] if neg else morceau
    if not cible:
        return []
 
    
    if len(cible) == 1 and cible[0] in m_guil:
        docs = set(traitement_guillemet(m_guil[cible[0]], positions, nom_doc, donnees))
    else:
        docs = set(traitement_requete(cible, positions, nom_doc, donnees, stop_words))
 
    if neg and donnees is not None:
        
        tous_les_docs = set(donnees.keys())
        return list(tous_les_docs - docs)
 
    return list(docs)
 
 
def traitement_requete(requete, positions, nom_doc=None, donnees=None, stop_words=None):
  docs = set()
  i = 0
  
  while i + 2 < len(requete):
    match = re.search(r"\\(\d+)", requete[i + 1])
    if match:
      docs.update(
          proximite_position(
              requete[i], requete[i + 2], int(match.group(1)), nom_doc, donnees
          )
      )
      requete = requete[:i] + requete[i + 3 :]
    
    else:
      i += 1
  if requete:
    docs.update(recherche_mots_simples(requete, nom_doc, donnees, stop_words))
  
  return list(docs)
 
 
def traitement_guillemet(requete, positions, nom_doc=None, donnees=None):
    return phrase_position(requete, nom_doc, donnees)

def joker(element, bigrammes_docs):
    if not bigrammes_docs:
        return []

    # Permet de récupérer uniquement le mot avec l'étoile
    m_star = re.findall(r"[A-Za-z0-9_-]*\*[A-Za-z0-9*_-]*", element.lower())
    mots_tr = []
    for morceau in m_star:
        if "*" in morceau and re.search(r"[a-z0-9]", morceau):
            m_not_star = morceau.replace("*", " ").strip()
            m_split = m_not_star.split()
            m_aux = m_not_star
            bigrammes = []

            def ajout_bigrammes(morceau_str):
                for bigramme in ngrams(morceau_str, 2):
                    bigrammes.append(bigramme)

            if len(m_split) == 1:
                if morceau[0] == "*" and morceau[-1] != "*":
                    m_aux = m_aux + "$"
                elif morceau[0] != "*" and morceau[-1] == "*":
                    m_aux = "$" + m_aux

                ajout_bigrammes(m_aux)
            else:
                m_aux = "$" + m_split[0]
                ajout_bigrammes(m_aux)
                if morceau[-1] != "*":
                    m_aux = m_split[-1] + "$"
                else:
                    m_aux = m_split[-1]
                ajout_bigrammes(m_aux)

            for i in range(1, len(m_split) - 1):
                m_aux = m_split[i]
                ajout_bigrammes(m_aux)

            mots_val = []
            if len(bigrammes) >= 1:
                bigramme = bigrammes[0]
                if bigramme in bigrammes_docs.keys():
                    mots_val = list(bigrammes_docs[bigrammes[0]])

            for i in range(1, len(bigrammes)):
                if bigrammes[i] in bigrammes_docs.keys():
                    mots_val = [mot for mot in mots_val if mot in bigrammes_docs[bigrammes[i]]]
                    if not mots_val:
                        break
                else:
                    mots_val = []
                    break

            regex = "^" + ".*".join(re.escape(m) for m in morceau.split("*")) + "$"
            mots_val = [mot for mot in mots_val if re.match(regex, mot)]
            for mot in mots_val:
                if mot not in mots_tr:
                    mots_tr.append(mot)

    return mots_tr


def expanser_requete(contenu, bigrammes_docs):
    mots = contenu.split()
    nouveaux_mots = []
    for element in mots:
        if "*" in element and re.search(r"[A-Za-z0-9]", element):
            nouveaux_mots.extend(joker(element, bigrammes_docs))
        else:
            nouveaux_mots.append(element)
    return nouveaux_mots


def lecture_requete(requetes, bigrammes_docs, nom_doc=None, donnees_globales=None, stop_words=None):
    if donnees_globales is None and nom_doc is not None:
        _,_,donnees_globales = charger_donnees(nom_doc)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")

    vocab = vocabulaire_corpus(donnees_globales) if donnees_globales is not None else None
    doc_rep = {}
    requetes_expansees = {}

    for id_rq, cont in requetes.items():
        cont, _ = requete_txtCorrige(cont, stop_words, vocab=vocab)

        mots = expanser_requete(cont, bigrammes_docs)
        requetes_expansees[id_rq] = " ".join(mots)

        positions = {"or": [],"and": [], "not": [],'"': [],"*": [],"backslash_chiffre": [],}

        for index, element in enumerate(mots):
            elt = element.lower()

            if elt in ("or", "and", "not"):
                positions[elt].append(index)
            if "*" in element and re.search(r"[A-Za-z0-9]", element):
                positions["*"].append(index)
            if re.search(r"\\\d", element):
                positions["backslash_chiffre"].append(index)

        text = " ".join(mots)
        m_g = {}
        for n, phrase in enumerate(re.findall(r'"([^"]*)"', text)):
            m_g[f"__phrase{n}__"] = phrase.split()
            text = text.replace(f'"{phrase}"', f" __phrase{n}__ ", 1)
        mots = text.replace('"', " ").split()

        result_rq = []
        for m_or in decouper_par_mot(mots, positions["or"]):
            m_and_pos = [idx for idx, el in enumerate(m_or) if el.lower() == "and"]

            if m_and_pos:
                sous_blocs_and = [eval_morceau(m_and,m_g,positions,nom_doc,donnees_globales,stop_words,)for m_and in decouper_par_mot(m_or, m_and_pos)]
                result_rq.append(sous_blocs_and)
            
            else:
                result_rq.append(eval_morceau(m_or,m_g,positions,nom_doc,donnees_globales,stop_words,))

        doc_rep[id_rq] = eval_blocs(result_rq)

    return doc_rep, requetes_expansees