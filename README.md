Multimodal Medical Triage and Clinical Evidence Agent

Présentation

Nous avons développé un outil pédagogique qui rassemble l'analyse d'une radiographie thoracique, les symptômes et des passages médicaux pour produire un rapport préliminaire avec références. Nous utilisons DenseNet121 pour la classification d'images, FAISS pour rechercher des passages et LangGraph pour organiser les étapes de l'agent. DeepSeek rédige le rapport ; Streamlit présente le dossier et les résultats.

    Radiographie -> DenseNet121 -> scores par pathologie
    Symptômes et contexte + scores -> LangGraph -> recherche FAISS -> DeepSeek -> rapport

Nous avons retenu PyTorch, Sentence Transformers, FAISS, LangGraph, DeepSeek, Streamlit et Arize Phoenix. Nous avons choisi FAISS pour rechercher localement dans notre corpus et LangGraph pour rendre les étapes de l'agent explicites. Nous ne disposons pas d'une comparaison expérimentale montrant que ces choix dépassent leurs alternatives.

L'application ne possède pas d'API FastAPI : Streamlit appelle directement les fonctions Python du modèle, du moteur de recherche et de l'agent.

Prérequis et installation

Nous utilisons Python 3.12. L'inférence locale peut fonctionner sur CPU. Nous avons entraîné le modèle dans un notebook Kaggle avec un GPU. Une clé DeepSeek et un accès au service sont nécessaires pour générer les rapports et exécuter l'évaluation de l'agent. Le premier chargement des embeddings peut aussi nécessiter un accès réseau.

Depuis PowerShell à la racine du dossier, créer l'environnement et installer les dépendances :

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Le fichier .env.example décrit la variable DEEPSEEK_API_KEY. L'application ne charge pas automatiquement un fichier .env. Nous pouvons définir la variable dans la session PowerShell ou placer la clé dans .streamlit/secrets.toml. Ne pas publier ce fichier ni la clé.

    $env:DEEPSEEK_API_KEY = Read-Host "Clé DeepSeek"

Données, entraînement et poids

Le notebook deep_learning/densenet121_chestxray14.ipynb utilise NIH ChestX-ray14 dans Kaggle. Ajouter les données au notebook par Add Input, activer un GPU dans les paramètres Kaggle et exécuter les cellules dans l'ordre. Le notebook lit /kaggle/input et écrit les résultats dans /kaggle/working. Les cellules d'évaluation produisent les métriques et la dernière cellule crée une archive des résultats.

Les poids densenet121_weighted.pth (environ 28,5 Mo) et thresholds.json sont attendus dans deep_learning/models. Ils sont présents dans notre copie locale et inclus dans le dépôt Git, il n'est donc pas nécessaire de les télécharger séparément. Pour les recréer, récupérer les fichiers produits par le notebook Kaggle.

Exécution

Depuis la racine du projet, lancer l'interface :

    .\.venv\Scripts\python.exe -m streamlit run streamlit_app/app.py

Dans un autre terminal PowerShell, lancer Phoenix avec le dossier local des traces :

    $env:PHOENIX_WORKING_DIR = (Join-Path (Get-Location) ".phoenix")
    .\.venv\Scripts\phoenix.exe serve

Ouvrir http://localhost:6006.

Pour reproduire l'évaluation de l'agent, avec Phoenix lancé, une clé valide et un accès réseau :

    .\.venv\Scripts\python.exe -m agentique.evaluation.eval_agent

Le script prévoit 17 cas pour chacune des configurations baseline et improved, soit 34 exécutions. Les deux utilisent l'alias deepseek-chat. Il enregistre ses résultats dans agentique/evaluation/evaluation_results_improved.json. Les appels au service peuvent prendre du temps et entraîner des frais.

Démonstration

Dans Streamlit, nous saisissons les informations du patient dans la barre latérale. L'onglet Imagerie affiche le cliché et les scores par pathologie avec leurs seuils. Les autres onglets présentent le contexte, les preuves retrouvées, le rapport et la trace de l'agent. Quand le contexte nécessaire manque, l'agent peut demander des informations complémentaires.

Structure du dossier

    deep_learning/       notebook Kaggle, inférence, modèle, seuils et métriques
    rag/                 recherche FAISS et passages médicaux
    agentique/           graphe LangGraph et évaluation de l'agent
    streamlit_app/       interface, style et exports
    .streamlit/          configuration locale de l'interface et clé privée
    .phoenix/            données et traces locales Phoenix
    .venv/               environnement Python local

Résultats et limites

Sur le jeu de test, deep_learning/metrics/metrics.json indique une AUROC macro de 0,7880, un macro-F1 de 0,3070, une précision macro de 0,2809 et un recall macro de 0,3950. Pour Pneumonia, deep_learning/metrics/per_class_metrics.csv indique un recall de 0,0793 sur 555 cas positifs. Les scores ne constituent pas des diagnostics et leur calibration clinique n'est pas démontrée.

Le script agentique/evaluation/eval_agent.py compare deux configurations du même agent (baseline et improved, alias deepseek-chat) sur 17 scénarios, soit 34 exécutions. Les résultats sont enregistrés dans agentique/evaluation/evaluation_results_improved.json. Sur ces 17 cas, la version improved obtient une pertinence moyenne de 4,47/5, une fiabilité de 3,88/5, une complétude de 4,00/5 et une sécurité de 4,65/5 (baseline : 4,41, 4,00, 4,18 et 4,53). Les écarts sont faibles et mitigés : aucune des deux versions ne domine nettement l'autre. Les références et les vérifications automatiques ne garantissent pas l'exactitude médicale du rapport.

Le projet est un outil pédagogique et ne remplace pas un avis médical.

Licence

Aucune licence n'a été définie.
