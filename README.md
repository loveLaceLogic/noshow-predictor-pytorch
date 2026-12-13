# No-Show Predictor (PyTorch)

Estimates the risk that a patient will miss a medical appointment, using a PyTorch neural network served through a FastAPI API and a web form.

> Student project trained on 2016 appointment data from Brazil. Not for real scheduling decisions.

![Web form](screenshots/web-form.png)

## How it works

1. `src/dataset.py` prepares 110,527 appointments as 94 numeric features.
2. `src/train.py` trains a small neural network and saves the model, scaler and column list.
3. `api/main.py` prepares each new patient the same way and returns a risk score from 0 to 1.
4. `web/index.html` sends the form to the API and shows the result.

## Data

The data is the Kaggle "Medical Appointment No Shows" dataset. About 20% of appointments are no-shows. It is split 70% training, 15% validation and 15% test.

## Results (test set)

ROC AUC: **0.70** (0.5 is random guessing, 1.0 is perfect).

| Cutoff | Precision | Recall | F1 | Appointments flagged |
|--------|-----------|--------|----|----------------------|
| 0.2 | 0.29 | 0.77 | 0.42 | 53% |
| 0.3 | 0.34 | 0.44 | 0.39 | 26% |
| 0.5 | 0.71 | 0.001 | 0.003 | under 0.1% |

**What I learned:** accuracy is misleading here. At the usual 0.5 cutoff the model is about 80% accurate but misses almost every no-show. A cutoff of 0.2 had the best F1 on the validation set and catches 77% of no-shows, but most flagged patients still attend. The right cutoff depends on the cost of a reminder compared with the cost of a missed appointment.

## Run it

```bash
git clone https://github.com/loveLaceLogic/noshow-predictor-pytorch.git
cd noshow-predictor-pytorch
conda env create -f environment.yml
conda activate noshow-predictor
pip install -r requirements.txt
python -m uvicorn api.main:app
```

Then open `web/index.html` in your browser. To retrain and evaluate:

```bash
python -m src.train
python -m src.eval
```

## Limitations

- The model has only modest predictive power.
- The same patient can appear in both training and test data, which may make results look better than they are.
- The data comes from one city in 2016.

## Next steps

- Add the number of days between booking and appointment as a feature
- Split the data by patient
- Compare against logistic regression
- Add automated tests