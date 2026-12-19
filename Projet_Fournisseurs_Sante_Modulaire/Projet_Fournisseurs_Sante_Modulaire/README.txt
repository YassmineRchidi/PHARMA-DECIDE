PROJET FOURNISSEURS DE SANTE - VERSION MODULAIRE

1. Placez votre fichier Excel dans le dossier data (ou conservez-le ailleurs).
   Le fichier doit contenir les feuilles :
   Fournisseurs, Quality, Supplier_Risk, Sustainability et Orders.

2. Ouvrez PowerShell dans le dossier Projet_Fournisseurs_Sante_Modulaire.

3. Installez les dépendances :
   python -m pip install -r requirements.txt

4. Lancez l'application :
   python -m streamlit run app.py

5. Dans l'application, importez votre classeur Excel.

IMPORTANT :
- Remplacez les poids par vos poids AHP définitifs dans modules/ahp.py
  ou directement dans l'interface.
- La variable cible du ML est is_late (0 = sans retard, 1 = avec retard).
- Le score de probabilité est une estimation du modèle, pas une garantie.
