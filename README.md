# CineScope v3: Movie Hit or Flop Predictor

CineScope is a web app that predicts whether a film will be a **HIT** or a **FLOP** at the box office. You enter a film's details (budget, runtime, release year, expected IMDb score and votes, genre, rating, country, production company, director and lead star) and the app shows the verdict, the estimated chance of a hit, and a confidence label.

A film counts as a **hit** when its box-office gross is **at least 1.5x its budget**. Otherwise it is a flop.

**Live site:** `<add your Render link here>`

---

## What's new in v3

- **Quick demo box.** Ten real films from the dataset (6 hits and 4 flops) appear as buttons. Click a title and the result ticket shows whether the film was a HIT or a FLOP, along with its budget, box office, return multiple, IMDb score, genre and rating. This shows the film's real outcome from the dataset, not the model's prediction, so it is quick to use in a live showcase.
- **Meet the team box.** Lists every team member and their role.
- **New `/api/showcase` endpoint** that serves the demo films from `showcase_movies.json`. If that file is missing, the site still works and the demo box stays empty.

### Demo films

| Film | Year | Return (gross / budget) | Outcome |
|---|---|---|---|
| Pulp Fiction | 1994 | 26.74x | Hit |
| The Shawshank Redemption | 1994 | 1.15x | Flop |
| Forrest Gump | 1994 | 12.33x | Hit |
| Fight Club | 1999 | 1.61x | Hit |
| American History X | 1998 | 1.19x | Flop |
| The Matrix | 1999 | 7.40x | Hit |
| Donnie Darko | 2001 | 1.16x | Flop |
| The Lord of the Rings: The Fellowship of the Ring | 2001 | 9.65x | Hit |
| Se7en | 1995 | 9.92x | Hit |
| Blade Runner | 1982 | 1.49x | Flop |

Some of these flops are well-loved films. They are marked as flops because they earned less than 1.5x their budget at the box office, not because of their quality.

---

## How it works

1. **Data.** `movies_updated.csv` has 4,000 films. After cleaning (removing duplicates, rows with no budget or gross, and runtime/score outliers), **2,439 films** remain: 1,157 hits and 1,282 flops.
2. **Features.** Budget, log budget, runtime, budget per minute, release year, IMDb score, votes, log votes, release month, and grouped genre, rating, country, company, director and lead star. Gross is left out of the features so the model does not see the answer.
3. **Models compared.** Logistic Regression, Decision Tree, Random Forest and Gradient Boosting, on an 80/20 stratified train-test split.
4. **Best model.** A tuned **Gradient Boosting** pipeline (`GridSearchCV`, 5-fold stratified cross-validation). Best settings: learning rate 0.05, max depth 4, 250 trees, subsample 0.8.
5. **Test results.** Accuracy 0.775, precision 0.787, recall 0.719, F1 0.751 and ROC-AUC 0.866.
6. **Deployment.** The pipeline is saved with `pickle`. A Flask backend loads it, checks the inputs, rebuilds the engineered features and returns the prediction. A single-page frontend (`index.html`) shows the result.

### Confidence labels

The app compares the hit probability to 50%:

| Distance from 50% | Label |
|---|---|
| 30 points or more | High confidence |
| 15 to 30 points | Moderate confidence |
| Less than 15 points | Close call |

---

## Project files

| File | Purpose |
|---|---|
| `app.py` | Flask backend. Serves the page and the three API endpoints. |
| `index.html` | The whole frontend: form, result ticket, demo films box, team box. |
| `best_movie_model.pkl` | The trained and tuned Gradient Boosting pipeline. |
| `model_options.json` | Dropdown values and slider ranges used by the app. |
| `showcase_movies.json` | The 10 demo films for the quick demo box. |
| `requirements.txt` | Library versions used for training, so the pickle loads correctly. |

### API endpoints

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/` | Serves `index.html` |
| GET | `/api/options` | Dropdown values and ranges |
| GET | `/api/showcase` | The demo films |
| POST | `/api/predict` | Returns `prediction` (hit or flop), `probability` and `confidence` |

---

## Run it on your computer

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

Keep all six files in the same folder. The library versions in `requirements.txt` must match the ones the model was trained with, otherwise the pickle may not load.

## Deploy on Render

1. Push all six files to the main folder of this GitHub repo.
2. On [render.com](https://render.com), choose **New + → Web Service** and connect the repo.
3. Use these settings:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:app`
4. Deploy. Render serves both the page and the predictions from one link.

On Render's free plan the site sleeps when nobody uses it, so the first load can take about a minute.

If you host `index.html` on a different site than the backend, set the `CORS_ORIGIN` environment variable on the backend to the address of that site, and put the backend address in `API_URL` at the top of the script in `index.html`.

---

## Limitations

- The model learned from films released **1980 to 2001**. Results for other years are outside what it has seen, and the app warns about this.
- Budgets and box-office figures are not adjusted for inflation.
- Expected IMDb score and votes are only known after a film is released, so for a new film they have to be estimated. The prediction is only as good as those estimates.
- Predictions are estimates based on historical data, not guarantees.

---

## Team

| Role | Member |
|---|---|
| Lead | Akash Kushwah |
| Data cleaning | Abhinav Tiwari and Anshul Sharma |
| Data visualization | Ankit Singh Verma |
| Data splitting | Ananya Sharma |
| Training models 1 and 2 | Anant Birla |
| Training models 3 and 4 | Abhinav Singh |
| Hyperparameter tuning and model evaluation | Anmol Singhal |
| Web app deployment and hosting | Abhinav Singh |

This was a field project in the entertainment domain.
