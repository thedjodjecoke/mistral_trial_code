# mistral_trial_code

Exemples de formulations variationnelles et d’intégration numérique.

## Contenu

- `notebooks/convergence_solution_biaisee.ipynb` : comparaison de la convergence vers une solution exacte et vers une solution biaisée par une erreur d’intégration.

## App Streamlit : KAN + PINN 1D interactive

Démo d’un KAN (package [`pykan`](https://pypi.org/project/pykan/)) entraîné comme un PINN pour
résoudre **-u''(x) = f(x)** sur ]0,1[ avec u(0) = u(1) = 0 et f(x) = π² sin(πx)
(solution exacte : u(x) = sin(πx)).

Les **points de contrôle** (u en x = 0.25, 0.5, 0.75) sont modifiables en direct via des sliders :
la prediction se met à jour pour montrer l’impact de ces contraintes sur la solution.

### Fichiers

- `app.py` : application Streamlit (sliders, graphiques interactifs, pertes).
- `pinn.py` : problème 1D, entraînement du KAN-PINN (pertes physique + bord + contrôle).
- `requirements.txt` : dépendances.

### Lancer

```bash
pip install -r requirements.txt
streamlit run app.py
```

> Note : pykan crée un dossier `model/` (checkpoints) dans le répertoire de travail, ignoré par git.
> Pour une réentraînement plus réactif, réduis le nombre d’itérations dans la barre latérale.
