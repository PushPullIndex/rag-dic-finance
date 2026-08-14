# RAG DIC Finance

Assistant conversationnel basé sur une architecture **RAG (Retrieval-Augmented Generation)** permettant d'interroger des **Documents d'Informations Clés (DIC)** de produits financiers.

Le projet répond à un cas d'usage d'un département **ALM (Asset and Liability Management)** d'une compagnie d'assurance vie. L'objectif est de faciliter la recherche d'informations dans un grand nombre de DIC tout en conservant la provenance documentaire des réponses.

Le pipeline est entièrement conçu pour fonctionner dans une **sandbox JupyterLab**, avec des modèles open weights et un stockage vectoriel local.

---

## Objectifs du projet

Le système doit permettre de :

- charger et analyser un ensemble de DIC au format PDF ;
- découper les documents en chunks exploitables par un système RAG ;
- créer des embeddings localement ;
- indexer les chunks dans une base vectorielle locale ;
- retrouver les passages pertinents à partir d'une question ;
- générer une réponse avec un modèle open weight ;
- fournir les documents et pages utilisés comme sources ;
- conserver un historique conversationnel ;
- évaluer automatiquement la qualité des réponses.

Une contrainte importante du projet est de ne pas utiliser d'API externe pour le traitement des DIC, afin de permettre une architecture adaptée à des données financières potentiellement confidentielles.

---

## Architecture

Le pipeline implémenté dans `RAG_DIC_finance.ipynb` suit l'architecture suivante :

```text
                    DIC/*.pdf
                        │
                        ▼
                 Chargement PDF
                        │
                        ▼
                Découpage en chunks
         RecursiveCharacterTextSplitter
          chunk_size = 1400 caractères
          chunk_overlap = 150 caractères
                        │
                        ▼
                    Embeddings
                    BAAI/bge-m3
                        │
                        ▼
                 Index vectoriel
                      FAISS
                        │
                        │
Question utilisateur ──┘
                        │
                        ▼
              Recherche sémantique
                        │
                        ▼
              Chunks sélectionnés
                        │
                        ▼
             Contexte documentaire
                        │
             Historique conversationnel
                        │
                        ▼
        Ministral-3-14B-Instruct-2512
                        │
                        ▼
                 Réponse générée
                        │
                        ▼
              Réponse + sources
```

---

## Technologies utilisées

Le projet utilise principalement :

- Python
- JupyterLab
- PyTorch
- Hugging Face Transformers
- LangChain
- BGE-M3
- FAISS
- Ministral 3
- BERTScore

### Modèle d'embedding

Les représentations vectorielles sont produites avec :

```text
BAAI/bge-m3
```

Les embeddings sont normalisés avant leur indexation dans FAISS.

### Modèle de génération

Le modèle utilisé pour générer les réponses est :

```text
mistralai/Ministral-3-14B-Instruct-2512
```

Le modèle est exécuté directement dans l'environnement de calcul.

---

## Structure du repository

```text
rag-dic-finance/
│
├── RAG_DIC_finance.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
├── DIC/
│   └── fichiers PDF...
│
└── dataset/
    ├── corpus.json
    ├── queries.json
    ├── relevant_docs.json
    ├── answers.json
    └── errors.json
```

L'index FAISS n'est pas fourni dans le repository.

Il est reconstruit localement lors de l'exécution du notebook à partir des documents présents dans `DIC/`.

---

## Installation

Le projet est prévu pour être exécuté dans une **sandbox JupyterLab disposant d'un GPU**.

Les dépendances Python sont disponibles dans :

```text
requirements.txt
```

Elles peuvent être installées avec :

```bash
pip install -r requirements.txt
```

> Le modèle Ministral utilisé étant volumineux, l'exécution nécessite une quantité importante de mémoire GPU.

Les modèles Hugging Face sont téléchargés lors de leur première utilisation puis peuvent être chargés depuis le cache de l'environnement lors des exécutions suivantes.

---

## Utilisation du notebook

Ouvrir :

```text
RAG_DIC_finance.ipynb
```

dans JupyterLab.

Après un redémarrage du kernel ou de la sandbox, les cellules doivent être exécutées dans l'ordre afin de reconstruire les objets nécessaires au pipeline.

### 1. Chargement des PDF

Les fichiers présents dans :

```text
DIC/
```

sont chargés et convertis en documents LangChain.

### 2. Chunking

Les pages des DIC sont découpées avec `RecursiveCharacterTextSplitter`.

La configuration retenue est :

```python
chunk_size = 1400
chunk_overlap = 150
```

Les très petits chunks de 20 caractères ou moins sont supprimés.

### 3. Embeddings

Les chunks sont transformés en vecteurs avec :

```text
BAAI/bge-m3
```

### 4. Indexation FAISS

Les embeddings sont indexés avec **FAISS** afin de permettre une recherche sémantique locale.

L'index étant reconstruit par le notebook, il n'est pas nécessaire de conserver un dossier `faiss_index/` dans le repository.

### 5. Chargement du LLM

Le notebook charge :

```text
mistralai/Ministral-3-14B-Instruct-2512
```

avec `transformers`.

Une fois le modèle chargé dans le kernel, il est déconseillé de relancer inutilement cette cellule car une seconde allocation du modèle peut entraîner une saturation de la mémoire GPU.

### 6. Pipeline RAG

Lorsqu'une question est posée :

1. FAISS recherche les chunks sémantiquement les plus proches ;
2. les chunks récupérés constituent le contexte documentaire ;
3. le contexte et la question sont transmis au modèle ;
4. Ministral génère la réponse ;
5. les métadonnées des chunks permettent d'indiquer le fichier DIC et la page source.

### 7. Mémoire conversationnelle

Le pipeline conserve également un historique des échanges.

Cela permet par exemple d'enchaîner :

```text
Utilisateur :
Quel est l'objectif du fonds Carmignac Sécurité ?

Utilisateur :
Et quel est son niveau de risque ?
```

L'historique permet au modèle de comprendre que la seconde question fait référence au fonds mentionné précédemment.

La taille de l'historique est limitée afin d'éviter une croissance excessive du contexte envoyé au modèle.

---

## Dataset d'évaluation

Le dossier `dataset/` contient les fichiers nécessaires à l'évaluation :

### `corpus.json`

Contient les corpus/chunks associés au benchmark.

### `queries.json`

Contient les questions utilisées pour tester le pipeline.

### `relevant_docs.json`

Contient les documents considérés comme pertinents pour chaque question.

### `answers.json`

Contient les réponses de référence.

### `errors.json`

Permet de conserver les éventuelles erreurs associées aux inférences.

Les différents fichiers utilisent des **UUID** permettant de réaliser les jointures entre les questions, réponses et documents.

Le dataset utilisé contient :

```text
Corpus        : 250
Questions     : 619
Relevant docs : 619
Answers       : 619
```

---

## Évaluation du pipeline

La qualité du système est mesurée avec **BERTScore**.

Chaque question du dataset d'évaluation est traitée indépendamment. L'historique conversationnel est donc vidé avant chaque question afin qu'une question précédente n'influence pas la suivante.

Les réponses générées sont ensuite comparées aux réponses attendues avec BERTScore.

### Résultats obtenus

L'évaluation sur les **619 questions** donne :

| Métrique | Résultat |
|---|---:|
| Precision moyenne | 0.676 |
| Recall moyen | 0.771 |
| **F1 BERTScore moyen** | **0.718** |
| **F1 BERTScore** | **71.79 %** |

L'objectif fixé pour le projet était :

```text
F1 BERTScore > 60 %
```

Le pipeline atteint donc le niveau de performance demandé avec un score de :

```text
71.79 %
```

---

## Limites de l'évaluation

Le résultat BERTScore doit être interprété avec précaution.

### BERTScore ne mesure pas directement l'exactitude factuelle

BERTScore mesure principalement la proximité sémantique entre la réponse générée et la réponse de référence.

Deux réponses peuvent donc obtenir une similarité importante alors que certaines informations précises sont incorrectes.

C'est particulièrement important pour des DIC contenant :

- des dates ;
- des pourcentages ;
- des niveaux de risque ;
- des durées ;
- des montants ;
- des indicateurs financiers.

Par exemple, une réponse peut identifier correctement les scénarios :

```text
Scénario favorable
Scénario intermédiaire
Scénario défavorable
```

tout en retournant des dates différentes de celles présentes dans la réponse de référence.

La structure et le sens général restent proches et peuvent donc produire un BERTScore relativement élevé malgré l'erreur factuelle.

Ainsi :

```text
BERTScore F1 = 71.79 %
```

ne signifie pas que **71,79 % des réponses sont factuellement exactes**.

---

## Limites du retrieval

Les DIC possèdent souvent des structures et formulations très similaires.

Une question générique peut donc conduire la recherche vectorielle à sélectionner un passage sémantiquement proche provenant d'un autre fonds.

Une autre difficulté vient du découpage des documents.

Une information peut être répartie entre plusieurs chunks :

```text
Chunk 1
Nom du fonds + début de la section

Chunk 2
Information recherchée

Chunk 3
Suite de la section
```

Le chunk contenant le nom du fonds peut alors obtenir un meilleur score de similarité que celui contenant précisément l'information recherchée.

Ces limites sont inhérentes à une architecture RAG reposant uniquement sur une recherche vectorielle dense.

---

## Limites du modèle génératif

Le modèle de langage peut également produire une information qui n'est pas explicitement présente dans le contexte récupéré.

Le prompt du RAG demande donc au modèle :

- d'utiliser uniquement le contexte documentaire ;
- d'indiquer qu'il ne connaît pas la réponse lorsque celle-ci n'est pas présente ;
- de répondre de manière concise.

Ces instructions réduisent les hallucinations mais ne peuvent pas garantir leur disparition complète.

---

## Améliorations possibles

Plusieurs évolutions pourraient être envisagées :

- recherche hybride combinant recherche vectorielle et recherche lexicale ;
- utilisation d'un reranker ;
- enrichissement des métadonnées avec le nom du fonds et son ISIN ;
- filtrage par produit lorsque le fonds est explicitement identifié ;
- optimisation du nombre de chunks récupérés ;
- amélioration du chunking ;
- ajout d'une métrique dédiée à l'exactitude des valeurs numériques ;
- comparaison de plusieurs modèles d'embeddings ;
- comparaison de plusieurs modèles de génération.

Ces améliorations augmenteraient toutefois la complexité du pipeline.

La version actuelle a été conservée volontairement simple puisqu'elle dépasse déjà le seuil de performance demandé lors de l'évaluation.

---

## Confidentialité

L'architecture est conçue pour fonctionner localement :

```text
DIC
 ↓
Chunking
 ↓
Embeddings
 ↓
FAISS
 ↓
Ministral
 ↓
Réponse
```

Aucune base vectorielle Cloud ni API propriétaire de génération n'est nécessaire au fonctionnement du pipeline.

Cette architecture permet ainsi de limiter l'exposition de documents financiers potentiellement confidentiels.