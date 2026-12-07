# Projet recherche documentaire
**Réalisé par :**  Sullivan Driant - Nathan Liczkowski

Le projet consiste à réaliser un moteur de recherche documentaire prenant en compte des requêtes plus ou moins complexes.

## Installation
Pour faire fonctionner le projet, il est nécessaire d'installer les bibliothèques requises. Un fichier `requirements.txt` permet de tout installer en une seule commande dans le terminal :

```bash
pip install -r requirements.txt
```
Vous aurez également besoin d'installer certaines ressources : 

```bash
python3 -c "import nltk; nltk.download(['stopwords', 'punkt', 'punkt_tab'])"
```

_Ces commandes doivent être réalisées dans un environnement virtuel._
## Utilisation
Pour lancer l'interface, exécutez le fichier `app.py` (un court temps d'attente peut être nécessaire au démarrage). Une fois que le terminal affiche :

> Running on http://127.0.0.1:5000

Copiez simplement cette adresse dans la barre d'adresse de votre navigateur.

_Il est possible que le port ne soit pas le 5000 : vérifiez l'adresse exacte indiquée dans le terminal._
