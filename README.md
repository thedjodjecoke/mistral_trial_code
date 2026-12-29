# mistral_trial_code

Exemples de formulations variationnelles et d’intégration numérique.

## Contenu

- `notebooks/convergence_solution_biaisee.ipynb` : comparaison de la convergence vers une solution exacte et vers une solution biaisée par une erreur d’intégration.

## App Streamlit : KAN [1, 5, 1] + PINN 1D

Démo d’un KAN (package [`pykan`](https://pypi.org/project/pykan/)) entraîné comme un PINN pour
résoudre **-u''(x) = f(x)** sur ]0,1[ avec u(0) = u(1) = 0 et f(x) = π² sin(πx)
(solution exacte : u(x) = sin(πx)).

L'application entraîne une première fois un réseau de taille **[1, 5, 1]**, puis permet de
modifier directement les paramètres **`coef`**, **`scale_base`** et **`scale_sp`** de chaque
couche dans un tableau. La prédiction et le résidu sont recalculés immédiatement, **sans
réentraînement ni appel à l'optimiseur**. La courbe entraînée reste affichée pour comparer
l'impact des modifications. Un bouton restaure les paramètres entraînés.

### Fichiers

- `app.py` : application Streamlit, entraînement initial et éditeur de paramètres.
- `pinn.py` : problème 1D, entraînement du KAN-PINN et calcul des dérivées.
- `requirements.txt` : dépendances.

### Lancer

```bash
pip install -r requirements.txt
streamlit run app.py
```

> Le KAN utilise `symbolic_enabled=False` et `auto_save=False` pour ne garder que la partie
> numérique et éviter la création de checkpoints. Les pertes affichées sont celles de
> l'entraînement initial, pas des pertes recalculées après modification manuelle.
